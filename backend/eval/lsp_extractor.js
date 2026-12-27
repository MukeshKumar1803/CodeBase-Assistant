/**
 * Offline leak-free LSP reference extractor using the TypeScript Language Service
 * (the same compiler engine backing VS Code's vscode.executeReferenceProvider).
 *
 * Trigger Source A ONLY: accepts symbol/identifier tokens extracted strictly
 * from the query text — never from ground-truth files or line numbers.
 *
 * Input (stdin JSON):
 *   {
 *     "workspace_dir": "<abs path>",
 *     "queries": [{ "id": "...", "symbols": ["createStore", ...] }, ...]
 *   }
 *
 * Output (stdout JSON):
 *   {
 *     "ts_version": "5.x.x",
 *     "indexed_files": 16,
 *     "results": {
 *       "<id>": {
 *         "resolved_symbols": ["createStore"],
 *         "decl_sites": [{ "symbol": "createStore", "file": "vanilla.ts", "line": 99 }],
 *         "references": [{ "file": "react.ts", "line": 2 }, ...]
 *       }
 *     }
 *   }
 */

"use strict";

const fs = require("fs");
const path = require("path");

const TS_PATH = path.resolve(
  __dirname,
  "..",
  "..",
  "extension",
  "node_modules",
  "typescript",
  "lib",
  "typescript.js"
);
const ts = require(TS_PATH);

const EXCLUDE_DIRS = new Set(["node_modules", "dist", "build", ".git", "coverage"]);
const SUPPORTED_EXTS = new Set([".js", ".jsx", ".ts", ".tsx"]);

function walkFiles(rootDir) {
  const out = [];
  function visit(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (!EXCLUDE_DIRS.has(entry.name)) {
          visit(path.join(dir, entry.name));
        }
      } else if (entry.isFile() && SUPPORTED_EXTS.has(path.extname(entry.name).toLowerCase())) {
        out.push(path.join(dir, entry.name));
      }
    }
  }
  visit(rootDir);
  return out.sort();
}

function collectDeclarationSites(sourceFile, symbolSet) {
  const hits = [];

  function checkName(nameNode) {
    if (!nameNode) return;
    if (ts.isIdentifier(nameNode) && symbolSet.has(nameNode.text)) {
      hits.push({ symbol: nameNode.text, pos: nameNode.getStart(sourceFile) });
    }
  }

  function visit(node) {
    if (
      ts.isFunctionDeclaration(node) ||
      ts.isClassDeclaration(node) ||
      ts.isInterfaceDeclaration(node) ||
      ts.isTypeAliasDeclaration(node) ||
      ts.isEnumDeclaration(node) ||
      ts.isVariableDeclaration(node) ||
      ts.isMethodDeclaration(node) ||
      ts.isPropertyDeclaration(node) ||
      ts.isPropertySignature(node) ||
      ts.isMethodSignature(node)
    ) {
      checkName(node.name);
    } else if (ts.isPropertyAssignment(node)) {
      // Captures store actions / object literal methods like `likeSong: async () => ...`
      checkName(node.name);
    } else if (ts.isExportSpecifier(node)) {
      checkName(node.name);
    }
    ts.forEachChild(node, visit);
  }

  visit(sourceFile);
  return hits;
}

function createService(rootDir, files) {
  const fileContents = new Map();
  for (const f of files) {
    fileContents.set(path.resolve(f), fs.readFileSync(f, "utf8"));
  }

  const normalizedSet = new Set(files.map((f) => path.resolve(f)));
  const compilerOptions = {
    allowJs: true,
    checkJs: false,
    jsx: ts.JsxEmit.React,
    target: ts.ScriptTarget.ESNext,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Node10,
    noEmit: true,
    skipLibCheck: true,
  };

  const host = {
    getScriptFileNames: () => Array.from(normalizedSet),
    getScriptVersion: () => "1",
    getScriptSnapshot: (fileName) => {
      const key = path.resolve(fileName);
      if (fileContents.has(key)) {
        return ts.ScriptSnapshot.fromString(fileContents.get(key));
      }
      if (!fs.existsSync(fileName)) return undefined;
      return ts.ScriptSnapshot.fromString(fs.readFileSync(fileName, "utf8"));
    },
    getCurrentDirectory: () => rootDir,
    getCompilationSettings: () => compilerOptions,
    getDefaultLibFileName: (options) => ts.getDefaultLibFilePath(options),
    fileExists: (fileName) => normalizedSet.has(path.resolve(fileName)) || ts.sys.fileExists(fileName),
    readFile: (fileName) => {
      const key = path.resolve(fileName);
      if (fileContents.has(key)) return fileContents.get(key);
      return ts.sys.readFile(fileName);
    },
    readDirectory: ts.sys.readDirectory,
    directoryExists: ts.sys.directoryExists,
    getDirectories: ts.sys.getDirectories,
  };

  return {
    service: ts.createLanguageService(host, ts.createDocumentRegistry()),
    normalizedSet,
  };
}

function main() {
  const rawInput = fs.readFileSync(0, "utf8");
  const payload = JSON.parse(rawInput);
  const workspaceDir = path.resolve(payload.workspace_dir);
  const queries = payload.queries || [];

  const files = walkFiles(workspaceDir);
  const { service, normalizedSet } = createService(workspaceDir, files);
  const program = service.getProgram();

  // Gather all unique symbols requested across all queries
  const allSymbols = new Set();
  for (const q of queries) {
    for (const s of q.symbols || []) {
      allSymbols.add(s);
    }
  }

  // Index declaration positions per symbol name across workspace files
  const declsBySymbol = new Map();
  for (const sym of allSymbols) {
    declsBySymbol.set(sym, []);
  }

  if (program && allSymbols.size > 0) {
    for (const absFile of files) {
      const sf = program.getSourceFile(path.resolve(absFile));
      if (!sf) continue;
      for (const hit of collectDeclarationSites(sf, allSymbols)) {
        const lc = sf.getLineAndCharacterOfPosition(hit.pos);
        declsBySymbol.get(hit.symbol).push({
          absFile: path.resolve(absFile),
          relFile: path.relative(workspaceDir, absFile).replace(/\\/g, "/"),
          pos: hit.pos,
          line: lc.line + 1,
        });
      }
    }
  }

  // Resolve references per symbol via ts.LanguageService.findReferences (cached)
  const refsCache = new Map();
  function resolveRefsForSymbol(sym) {
    if (refsCache.has(sym)) return refsCache.get(sym);
    const decls = declsBySymbol.get(sym) || [];
    const seen = new Set();
    const refs = [];

    for (const d of decls) {
      let found;
      try {
        found = service.findReferences(d.absFile, d.pos) || [];
      } catch {
        continue;
      }
      for (const group of found) {
        for (const r of group.references || []) {
          const rfAbs = path.resolve(r.fileName);
          if (!normalizedSet.has(rfAbs)) continue;
          const rSf = program.getSourceFile(rfAbs);
          if (!rSf) continue;
          const line = rSf.getLineAndCharacterOfPosition(r.textSpan.start).line + 1;
          const rel = path.relative(workspaceDir, rfAbs).replace(/\\/g, "/");
          if (rel.startsWith("..")) continue;
          const key = `${rel}:${line}`;
          if (!seen.has(key)) {
            seen.add(key);
            refs.push({ file: rel, line });
          }
        }
      }
    }

    const res = {
      decl_sites: decls.map((d) => ({ symbol: sym, file: d.relFile, line: d.line })),
      references: refs,
    };
    refsCache.set(sym, res);
    return res;
  }

  const results = {};
  for (const q of queries) {
    const seen = new Set();
    const references = [];
    const resolvedSymbols = [];
    const declSites = [];

    for (const sym of q.symbols || []) {
      const symRes = resolveRefsForSymbol(sym);
      if (symRes.decl_sites.length > 0) {
        resolvedSymbols.push(sym);
        declSites.push(...symRes.decl_sites);
      }
      for (const ref of symRes.references) {
        const key = `${ref.file}:${ref.line}`;
        if (!seen.has(key)) {
          seen.add(key);
          references.push(ref);
        }
      }
    }

    results[q.id] = {
      resolved_symbols: resolvedSymbols,
      decl_sites: declSites,
      references,
    };
  }

  process.stdout.write(
    JSON.stringify({
      ts_version: ts.version,
      indexed_files: files.length,
      results,
    })
  );
}

main();
