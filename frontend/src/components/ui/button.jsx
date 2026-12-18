import * as React from 'react';
import { cva } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl text-sm font-semibold transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#F4A261]/40 disabled:pointer-events-none disabled:opacity-60 cursor-pointer',
  {
    variants: {
      variant: {
        default:
          'bg-[#F4A261] text-white shadow-sm hover:bg-[#EE944D] active:scale-[0.99]',
        soft:
          'bg-[#FCE8D5] text-[#333333] border border-[#F3E4D5] hover:bg-[#F9DEC4]',
        outline:
          'border border-[#F3E4D5] bg-[#FFFFFF] text-[#333333] hover:bg-[#FFF5EB] hover:border-[#F4A261]',
        ghost:
          'text-[#333333] hover:bg-[#FFF5EB]',
        link:
          'text-[#F4A261] underline-offset-4 hover:underline p-0 h-auto font-semibold',
      },
      size: {
        default: 'h-11 px-5 py-2.5',
        sm: 'h-9 rounded-lg px-3.5 text-xs',
        lg: 'h-12 rounded-xl px-6 text-sm',
        icon: 'h-10 w-10',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  }
);

const Button = React.forwardRef(
  ({ className, variant, size, ...props }, ref) => (
    <button
      ref={ref}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
);

Button.displayName = 'Button';

export { Button, buttonVariants };
