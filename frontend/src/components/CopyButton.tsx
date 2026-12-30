import React, { useEffect, useRef, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import { EASE_OUT } from '../motion';

export const CopyButton: React.FC<{
  value: string;
  idleLabel: string;
  copiedLabel?: string;
  className?: string;
  title?: string;
  testId?: string;
  onCopied?: () => void;
  onError?: (message: string) => void;
}> = ({
  value,
  idleLabel,
  copiedLabel = 'Copied',
  className,
  title,
  testId,
  onCopied,
  onError,
}) => {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);
  const reduceMotion = useReducedMotion();

  useEffect(() => () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
  }, []);

  const handleCopy = async () => {
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error('Clipboard access unavailable');
      }
      await navigator.clipboard.writeText(value);
      setCopied(true);
      onCopied?.();
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        setCopied(false);
      }, 1800);
    } catch (err: any) {
      onError?.(err?.message || 'Could not copy. Select and copy it manually.');
    }
  };

  return (
    <button
      type="button"
      className={`copy-btn${copied ? ' is-copied' : ''}${className ? ` ${className}` : ''}`}
      onClick={() => void handleCopy()}
      title={title || idleLabel}
      data-testid={testId}
    >
      <span className="copy-btn-icon" aria-hidden="true">
        <AnimatePresence mode="wait" initial={false}>
          <motion.span
            key={copied ? 'check' : 'copy'}
            initial={reduceMotion ? false : { opacity: 0, scale: 0.72, y: 3 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={reduceMotion ? undefined : { opacity: 0, scale: 0.72, y: -3 }}
            transition={{ duration: 0.16, ease: EASE_OUT }}
          >
            {copied ? <Check size={13} /> : <Copy size={13} />}
          </motion.span>
        </AnimatePresence>
      </span>
      <span>{copied ? copiedLabel : idleLabel}</span>
    </button>
  );
};
