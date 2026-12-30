import React from 'react';
import NumberFlow, { type Format } from '@number-flow/react';
import { useReducedMotion } from 'motion/react';
import { NUMBER_OPACITY_TIMING, NUMBER_TIMING } from '../motion';

function numberFlowReady(): boolean {
  if (typeof window === 'undefined' || typeof customElements === 'undefined') return false;
  if (/jsdom/i.test(window.navigator.userAgent)) return false;
  const ctor = customElements.get('number-flow-react');
  return Boolean(ctor);
}

function formatPlain(value: number, format?: Format, prefix?: string, suffix?: string): string {
  const safe = Number.isFinite(value) ? value : 0;
  const body = format ? new Intl.NumberFormat(undefined, format).format(safe) : String(safe);
  return `${prefix ?? ''}${body}${suffix ?? ''}`;
}

export const AnimatedNumber: React.FC<{
  value: number;
  className?: string;
  prefix?: string;
  suffix?: string;
  format?: Format;
}> = ({ value, className, prefix, suffix, format }) => {
  const reduceMotion = useReducedMotion();
  const safe = Number.isFinite(value) ? value : 0;
  const classes = className ? `animated-number ${className}` : 'animated-number';
  if (!numberFlowReady()) {
    return <span className={classes}>{formatPlain(safe, format, prefix, suffix)}</span>;
  }
  return (
    <NumberFlow
      className={classes}
      value={safe}
      prefix={prefix}
      suffix={suffix}
      format={format}
      animated={!reduceMotion}
      respectMotionPreference
      transformTiming={NUMBER_TIMING}
      spinTiming={NUMBER_TIMING}
      opacityTiming={NUMBER_OPACITY_TIMING}
    />
  );
};
