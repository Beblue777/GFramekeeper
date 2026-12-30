import React from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { EASE_OUT, MOTION } from '../motion';

export const ProgressFill: React.FC<{ value: number }> = ({ value }) => {
  const reduceMotion = useReducedMotion();
  const width = `${Math.max(0, Math.min(100, value))}%`;
  return (
    <motion.div
      className="progress-fill"
      initial={false}
      animate={{ width }}
      transition={reduceMotion ? { duration: 0 } : { duration: MOTION.progress, ease: EASE_OUT }}
    />
  );
};
