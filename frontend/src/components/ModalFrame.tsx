import React from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { EASE_OUT, MOTION } from '../motion';

type ModalFrameProps = {
  children: React.ReactNode;
  onBackdropClick?: () => void;
  backdropTestId?: string;
  cardTestId?: string;
  cardClassName?: string;
  cardStyle?: React.CSSProperties;
  backdropStyle?: React.CSSProperties;
};

export const ModalFrame = React.forwardRef<HTMLDivElement, ModalFrameProps>(function ModalFrame(
  {
    children,
    onBackdropClick,
    backdropTestId,
    cardTestId,
    cardClassName = 'modal-card',
    cardStyle,
    backdropStyle,
  },
  ref,
) {
  const reduceMotion = useReducedMotion();
  return (
    <motion.div
      ref={ref}
      className="modal-backdrop"
      style={backdropStyle}
      onClick={onBackdropClick}
      data-testid={backdropTestId}
      initial={reduceMotion ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={reduceMotion ? undefined : { opacity: 0 }}
      transition={{ duration: reduceMotion ? 0 : 0.2, ease: EASE_OUT }}
    >
      <motion.div
        className={cardClassName}
        style={cardStyle}
        data-testid={cardTestId}
        onClick={(e) => e.stopPropagation()}
        initial={reduceMotion ? false : { opacity: 0, y: 14, scale: 0.975 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        exit={reduceMotion ? undefined : { opacity: 0, y: 8, scale: 0.985 }}
        transition={{ duration: reduceMotion ? 0 : MOTION.modal, ease: EASE_OUT }}
      >
        {children}
      </motion.div>
    </motion.div>
  );
});
