// Main app entry point
import React from 'react';
import { PlayerControls } from './components/PlayerControls';
import { usePlayback } from './hooks/usePlayback';

const DEMO_PLAYLIST = [
  { id: '1', title: 'Track One', artist: 'Artist A', url: '/audio/track1.mp3', duration: 210 },
  { id: '2', title: 'Track Two', artist: 'Artist B', url: '/audio/track2.mp3', duration: 185 },
];

export default function App() {
  const { audioRef, currentTrack, isPlaying, changeTrack } = usePlayback(DEMO_PLAYLIST);

  return (
    <div className="app">
      <h1>Music Player</h1>
      {currentTrack && (
        <div className="now-playing">
          <span>{currentTrack.title}</span> — <span>{currentTrack.artist}</span>
        </div>
      )}
      <PlayerControls audioRef={audioRef} onTrackChange={changeTrack} />
      <audio ref={audioRef} src={currentTrack?.url} />
    </div>
  );
}
