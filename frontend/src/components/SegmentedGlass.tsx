import React, { useLayoutEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { SEG_SPRING } from '../motion';

type PillBox = { left: number; top: number; width: number; height: number };

export const SegmentedGlass: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({
  className,
  children,
  ...rest
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [pill, setPill] = useState<PillBox | null>(null);
  const reduceMotion = useReducedMotion();

  const measure = () => {
    const root = rootRef.current;
    if (!root) return;
    const active = root.querySelector<HTMLElement>('button.is-active, button.btn-primary, button[aria-selected="true"]');
    if (!active) {
      setPill(null);
      return;
    }
    const rootBox = root.getBoundingClientRect();
    const activeBox = active.getBoundingClientRect();
    const next = {
      left: activeBox.left - rootBox.left,
      top: activeBox.top - rootBox.top,
      width: activeBox.width,
      height: activeBox.height,
    };
    setPill((prev) => (
      prev
      && prev.left === next.left
      && prev.top === next.top
      && prev.width === next.width
      && prev.height === next.height
        ? prev
        : next
    ));
  };

  useLayoutEffect(() => {
    measure();
  }, [children]);

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!root || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => measure());
    observer.observe(root);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      ref={rootRef}
      className={className ? `segmented-glass ${className}` : 'segmented-glass'}
      {...rest}
    >
      {pill && (
        <motion.span
          className="segmented-pill"
          aria-hidden="true"
          initial={false}
          animate={pill}
          transition={reduceMotion ? { duration: 0 } : SEG_SPRING}
        />
      )}
      {children}
    </div>
  );
};
