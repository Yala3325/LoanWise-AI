import * as React from 'react';
import { cn } from '@/lib/utils';

function Badge({ className, variant = 'default', ...props }) {
  const variants = {
    default: 'bg-[#FCE8D5] text-[#333333] border border-[#F4A261]/50',
    soft: 'bg-[#FFF5EB] text-[#777777] border border-[#F3E4D5]',
    outline: 'bg-[#FFFFFF] text-[#333333] border border-[#F3E4D5]',
  };

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold',
        variants[variant] || variants.default,
        className
      )}
      {...props}
    />
  );
}

export { Badge };
