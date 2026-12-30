import React from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { EASE_OUT, MOTION } from '../motion';

export const PaneStage: React.FC<{ stageKey: string; children: React.ReactNode }> = ({
  stageKey,
  children,
}) => {
  const reduceMotion = useReducedMotion();
  return (
    <motion.div
      key={stageKey}
      className="main-pane-stage"
      initial={reduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: reduceMotion ? 0 : MOTION.pane, ease: EASE_OUT }}
    >
      {children}
    </motion.div>
  );
};
