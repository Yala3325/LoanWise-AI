import { useMemo, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Lock,
} from 'lucide-react';

import { resetPassword } from '@/api';
import { AuthLayout } from '@/components/AuthLayout';
import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { evaluatePasswordStrength } from '@/utils/passwordStrength';

export default function ResetPasswordPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const token = searchParams.get('token') || '';

  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [successMessage, setSuccessMessage] = useState('');

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');
    setSuccessMessage('');

    if (!token || token.trim().length < 16) {
      setError('Missing or invalid password reset token. Please request a new reset link.');
      return;
    }

    if (strength.score < 5) {
      setError(
        'Password must be at least 8 characters and include uppercase, lowercase, a number, and a special character.'
      );
      return;
    }

    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }

    setLoading(true);
    try {
      const response = await resetPassword({
        token: token.trim(),
        password,
        confirm_password: confirmPassword,
      });
      setSuccessMessage(
        response?.message || 'Your password has been reset successfully.'
      );
      setTimeout(() => navigate('/login', { replace: true }), 2000);
    } catch (err) {
      const detail = err.response?.data?.detail;
      setError(
        typeof detail === 'string'
          ? detail
          : 'Unable to reset password. The link may have expired.'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthLayout
      title="Reset Password"
      subtitle="Choose a new strong password for your LoanWise AI account."
    >
      <Card>
        <CardContent className="p-6 sm:p-7 space-y-5">
          {!token && (
            <Alert variant="error">
              <AlertCircle className="h-4.5 w-4.5 text-[#F4A261] shrink-0 mt-0.5" />
              <span className="text-xs sm:text-sm font-medium">
                No reset token was found in this URL. Please request a new password reset link.
              </span>
            </Alert>
          )}

          {error && (
            <Alert variant="error">
              <AlertCircle className="h-4.5 w-4.5 text-[#F4A261] shrink-0 mt-0.5" />
              <span className="text-xs sm:text-sm font-medium">{error}</span>
            </Alert>
          )}

          {successMessage && (
            <Alert variant="success">
              <CheckCircle2 className="h-4.5 w-4.5 text-[#F4A261] shrink-0 mt-0.5" />
              <span className="text-xs sm:text-sm font-medium">
                {successMessage} Redirecting to Sign In...
              </span>
            </Alert>
          )}

          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            <div className="space-y-2">
              <Label htmlFor="reset-password">New Password</Label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#777777] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <Input
                  id="reset-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  placeholder="Enter new password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="pl-10 pr-11"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="absolute right-3 top-1/2 -translate-y-1/2 rounded-lg p-1 text-[#777777] hover:bg-[#FFF5EB] hover:text-[#333333]"
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" />
                  ) : (
                    <Eye className="h-4 w-4" />
                  )}
                </button>
              </div>

              {password.length > 0 && (
                <div className="rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-[#777777]">Strength</span>
                    <span className="font-bold text-[#333333]">
                      {strength.label}
                    </span>
                  </div>
                  <div className="grid grid-cols-5 gap-1.5">
                    {[1, 2, 3, 4, 5].map((step) => (
                      <div
                        key={step}
                        className="h-1.5 rounded-full"
                        style={{
                          backgroundColor:
                            strength.score >= step ? '#F4A261' : '#FCE8D5',
                        }}
                      />
                    ))}
                  </div>
                  <div className="flex flex-wrap gap-1.5 text-[11px] text-[#777777]">
                    {strength.score === 5 && (
                      <span className="inline-flex items-center gap-1 font-semibold text-[#333333]">
                        <Check className="h-3.5 w-3.5 text-[#F4A261]" /> All
                        requirements met
                      </span>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="space-y-2">
              <Label htmlFor="reset-confirm">Confirm New Password</Label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#777777] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <Input
                  id="reset-confirm"
                  type={showConfirm ? 'text' : 'password'}
                  autoComplete="new-password"
                  placeholder="Confirm new password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  className="pl-10 pr-11"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowConfirm((prev) => !prev)}
                  aria-label={showConfirm ? 'Hide password' : 'Show password'}
                  className="absolute right-3 top-1/2 -translate-y-1/2 rounded-lg p-1 text-[#777777] hover:bg-[#FFF5EB] hover:text-[#333333]"
                >
                  {showConfirm ? (
                    <EyeOff className="h-4 w-4" />
                  ) : (
                    <Eye className="h-4 w-4" />
                  )}
                </button>
              </div>
            </div>

            <Button
              type="submit"
              disabled={loading || !token}
              className="w-full h-11 text-sm font-bold"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Updating Password...
                </>
              ) : (
                'Reset Password'
              )}
            </Button>
          </form>

          <div className="pt-4 border-t border-[#F3E4D5] text-center">
            <Link
              to="/login"
              className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#F4A261] hover:underline"
            >
              <ArrowLeft className="h-4 w-4" />
              Back to Sign In
            </Link>
          </div>
        </CardContent>
      </Card>
    </AuthLayout>
  );
}
