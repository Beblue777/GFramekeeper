import React from 'react';
import { watchProgressFraction } from '../playback';
import type { VideoItem } from '../types';

export const WatchProgressBar: React.FC<{
  video: Pick<VideoItem, 'id' | 'playback_position_sec' | 'duration'>;
}> = ({ video }) => {
  const fraction = watchProgressFraction(video);
  if (fraction == null) return null;
  const width = `${Math.round(fraction * 1000) / 10}%`;
  return (
    <div className="watch-progress" data-testid={`watch-progress-${video.id}`} aria-hidden="true">
      <span style={{ width }} />
    </div>
  );
};
