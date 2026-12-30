export const EASE_OUT: [number, number, number, number] = [0.22, 1, 0.36, 1];
export const EASE_OUT_CSS = 'cubic-bezier(0.22, 1, 0.36, 1)';

export const MOTION = {
  press: 0.12,
  hover: 0.16,
  pane: 0.2,
  modal: 0.24,
  toastIn: 0.24,
  toastOut: 0.18,
  progress: 0.36,
  number: 560,
} as const;

export const SEG_SPRING = {
  type: 'spring' as const,
  stiffness: 460,
  damping: 36,
  mass: 0.72,
};

export const NUMBER_TIMING = {
  duration: MOTION.number,
  easing: EASE_OUT_CSS,
};

export const NUMBER_OPACITY_TIMING = {
  duration: 240,
  easing: 'ease-out',
};
