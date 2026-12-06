// Custom hook for managing playback state
import { useState, useCallback, useRef, useEffect } from 'react';

interface Track {
  id: string;
  title: string;
  artist: string;
  url: string;
  duration: number;
}

interface PlaybackState {
  currentTrack: Track | null;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
}

export function usePlayback(playlist: Track[]) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [state, setState] = useState<PlaybackState>({
    currentTrack: playlist[0] || null,
    isPlaying: false,
    currentTime: 0,
    duration: 0,
  });

  const play = useCallback(async () => {
    if (audioRef.current) {
      await audioRef.current.play();
      setState(prev => ({ ...prev, isPlaying: true }));
    }
  }, []);

  const pause = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      setState(prev => ({ ...prev, isPlaying: false }));
    }
  }, []);

  const seekTo = useCallback((time: number) => {
    if (audioRef.current) {
      audioRef.current.currentTime = time;
      setState(prev => ({ ...prev, currentTime: time }));
    }
  }, []);

  const changeTrack = useCallback((direction: 'next' | 'prev') => {
    const currentIndex = playlist.findIndex(t => t.id === state.currentTrack?.id);
    let nextIndex: number;
    if (direction === 'next') {
      nextIndex = (currentIndex + 1) % playlist.length;
    } else {
      nextIndex = (currentIndex - 1 + playlist.length) % playlist.length;
    }
    setState(prev => ({
      ...prev,
      currentTrack: playlist[nextIndex],
      currentTime: 0,
    }));
  }, [playlist, state.currentTrack]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const onTimeUpdate = () => setState(prev => ({ ...prev, currentTime: audio.currentTime }));
    const onDurationChange = () => setState(prev => ({ ...prev, duration: audio.duration }));
    audio.addEventListener('timeupdate', onTimeUpdate);
    audio.addEventListener('durationchange', onDurationChange);
    return () => {
      audio.removeEventListener('timeupdate', onTimeUpdate);
      audio.removeEventListener('durationchange', onDurationChange);
    };
  }, []);

  return { ...state, audioRef, play, pause, seekTo, changeTrack };
}
