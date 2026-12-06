// A simple React component for testing chunking + embedding
import React, { useState } from 'react';

interface PlayerControlsProps {
  audioRef: React.RefObject<HTMLAudioElement>;
  onTrackChange: (direction: 'next' | 'prev') => void;
}

export function PlayerControls({ audioRef, onTrackChange }: PlayerControlsProps) {
  const [isPlaying, setIsPlaying] = useState(false);
  const [volume, setVolume] = useState(0.8);

  function togglePlayback() {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      audio.play();
      setIsPlaying(true);
    } else {
      audio.pause();
      setIsPlaying(false);
    }
  }

  function handleVolumeChange(e: React.ChangeEvent<HTMLInputElement>) {
    const newVolume = parseFloat(e.target.value);
    setVolume(newVolume);
    if (audioRef.current) {
      audioRef.current.volume = newVolume;
    }
  }

  function skipTrack(direction: 'next' | 'prev') {
    onTrackChange(direction);
    setIsPlaying(true);
  }

  return (
    <div className="player-controls">
      <button onClick={() => skipTrack('prev')}>⏮</button>
      <button onClick={togglePlayback}>
        {isPlaying ? '⏸' : '▶'}
      </button>
      <button onClick={() => skipTrack('next')}>⏭</button>
      <input
        type="range"
        min="0"
        max="1"
        step="0.01"
        value={volume}
        onChange={handleVolumeChange}
      />
    </div>
  );
}
