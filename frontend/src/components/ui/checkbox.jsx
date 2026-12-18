import * as React from 'react';
import { Check } from 'lucide-react';
import { cn } from '@/lib/utils';

const Checkbox = React.forwardRef(
  ({ className, checked, onCheckedChange, id, ...props }, ref) => (
    <button
      type="button"
      role="checkbox"
      id={id}
      aria-checked={Boolean(checked)}
      ref={ref}
      onClick={() => onCheckedChange?.(!checked)}
      className={cn(
        'peer inline-flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-md border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#F4A261]/40 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer',
        checked
          ? 'border-[#F4A261] bg-[#F4A261] text-white'
          : 'border-[#F3E4D5] bg-[#FFFFFF] hover:border-[#F4A261]',
        className
      )}
      {...props}
    >
      {checked && <Check className="h-3.5 w-3.5 stroke-[3]" />}
    </button>
  )
);

Checkbox.displayName = 'Checkbox';

export { Checkbox };
