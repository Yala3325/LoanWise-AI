import * as React from 'react';
import { cn } from '@/lib/utils';

const Alert = React.forwardRef(({ className, variant = 'default', ...props }, ref) => {
  const styles =
    variant === 'error'
      ? 'border-[#F4A261] bg-[#FFF5EB] text-[#333333]'
      : variant === 'success'
      ? 'border-[#F4A261] bg-[#FCE8D5] text-[#333333]'
      : 'border-[#F3E4D5] bg-[#FFF5EB] text-[#333333]';

  return (
    <div
      ref={ref}
      role="alert"
      className={cn(
        'flex items-start gap-3 rounded-xl border px-4 py-3 text-sm leading-relaxed',
        styles,
        className
      )}
      {...props}
    />
  );
});

Alert.displayName = 'Alert';

export { Alert };
