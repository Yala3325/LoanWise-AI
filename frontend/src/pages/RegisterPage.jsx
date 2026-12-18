import { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  Check,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
  User,
} from 'lucide-react';

import { AuthLayout } from '@/components/AuthLayout';
import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { Checkbox } from '@/components/ui/checkbox';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { useAuth } from '@/context/AuthContext';

const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function evaluatePasswordStrength(password) {
  const checks = {
    length: password.length >= 8,
    upper: /[A-Z]/.test(password),
    lower: /[a-z]/.test(password),
    number: /[0-9]/.test(password),
    special: /[^A-Za-z0-9]/.test(password),
  };

  const score = Object.values(checks).filter(Boolean).length;
  const label =
    score <= 2 ? 'Weak' : score === 3 ? 'Fair' : score === 4 ? 'Good' : 'Strong';

  return { checks, score, label };
}

export default function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [termsAccepted, setTermsAccepted] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');

    const cleanedName = fullName.trim().replace(/\s+/g, ' ');
    const trimmedEmail = email.trim().toLowerCase();

    if (cleanedName.length < 2) {
      setError('Full name must be at least 2 characters.');
      return;
    }
    if (!EMAIL_REGEX.test(trimmedEmail)) {
      setError('Please enter a valid email address.');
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
    if (!termsAccepted) {
      setError('Please accept the Terms and Conditions to create your account.');
      return;
    }

    setLoading(true);
    try {
      await register({
        full_name: cleanedName,
        email: trimmedEmail,
        password,
        confirm_password: confirmPassword,
        terms_accepted: termsAccepted,
      });
      navigate('/', { replace: true });
    } catch (err) {
      const detail = err.response?.data?.detail;
      if (Array.isArray(detail) && detail[0]?.msg) {
        setError(detail[0].msg);
      } else {
        setError(
          typeof detail === 'string'
            ? detail
            : 'Unable to create your account right now. Please try again.'
        );
      }
    } finally {
      setLoading(false);
    }
  };

  const criteriaList = [
    { key: 'length', text: '8+ characters' },
    { key: 'upper', text: 'Uppercase letter' },
    { key: 'lower', text: 'Lowercase letter' },
    { key: 'number', text: 'Number' },
    { key: 'special', text: 'Special character' },
  ];

  return (
    <AuthLayout
      title="Create Your Account"
      subtitle="Join LoanWise AI to evaluate loan applications with transparent explainability."
    >
      <Card>
        <CardContent className="p-6 sm:p-7">
          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            {error && (
              <Alert variant="error">
                <AlertCircle className="h-4.5 w-4.5 text-[#F4A261] shrink-0 mt-0.5" />
                <span className="text-xs sm:text-sm font-medium">{error}</span>
              </Alert>
            )}

            <div className="space-y-2">
              <Label htmlFor="register-name">Full Name</Label>
              <div className="relative">
                <User className="h-4 w-4 text-[#777777] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <Input
                  id="register-name"
                  type="text"
                  autoComplete="name"
                  placeholder="Alex Morgan"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="pl-10"
                  required
                />
              </div>
            </div>

            <div className="space-y-2">
              <Label htmlFor="register-email">Email Address</Label>
              <div className="relative">
                <Mail className="h-4 w-4 text-[#777777] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <Input
                  id="register-email"
                  type="email"
                  autoComplete="email"
                  placeholder="name@company.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="pl-10"
                  required
                />
              </div>
            </div>

            <div className="space-y-2">
              <Label htmlFor="register-password">Password</Label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#777777] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <Input
                  id="register-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  placeholder="Create a strong password"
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

              {/* Password Strength Indicator */}
              {password.length > 0 && (
                <div className="rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-3 space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-[#777777]">
                      Password strength
                    </span>
                    <span className="font-bold text-[#333333]">
                      {strength.label}
                    </span>
                  </div>

                  <div className="grid grid-cols-5 gap-1.5">
                    {[1, 2, 3, 4, 5].map((step) => (
                      <div
                        key={step}
                        className="h-1.5 rounded-full transition-colors"
                        style={{
                          backgroundColor:
                            strength.score >= step ? '#F4A261' : '#FCE8D5',
                        }}
                      />
                    ))}
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    {criteriaList.map((item) => {
                      const met = strength.checks[item.key];
                      return (
                        <span
                          key={item.key}
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium border ${
                            met
                              ? 'border-[#F4A261] bg-[#FCE8D5] text-[#333333]'
                              : 'border-[#F3E4D5] bg-[#FFFFFF] text-[#777777]'
                          }`}
                        >
                          {met && <Check className="h-3 w-3 text-[#F4A261]" />}
                          {item.text}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            <div className="space-y-2">
              <Label htmlFor="register-confirm">Confirm Password</Label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#777777] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <Input
                  id="register-confirm"
                  type={showConfirm ? 'text' : 'password'}
                  autoComplete="new-password"
                  placeholder="Re-enter your password"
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

            <label
              htmlFor="terms-accepted"
              className="flex items-start gap-2.5 pt-1 text-xs leading-relaxed text-[#777777] cursor-pointer select-none"
            >
              <Checkbox
                id="terms-accepted"
                checked={termsAccepted}
                onCheckedChange={setTermsAccepted}
                className="mt-0.5"
              />
              <span>
                I agree to the{' '}
                <span className="font-semibold text-[#333333]">
                  Terms and Conditions
                </span>{' '}
                and understand that LoanWise AI provides decision-support insights.
              </span>
            </label>

            <Button
              type="submit"
              disabled={loading}
              className="w-full h-11 text-sm font-bold"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Creating Account...
                </>
              ) : (
                'Create Account'
              )}
            </Button>
          </form>

          <div className="mt-6 pt-5 border-t border-[#F3E4D5] text-center text-sm text-[#777777]">
            Already have an account?{' '}
            <Link
              to="/login"
              className="font-bold text-[#F4A261] hover:underline"
            >
              Sign In
            </Link>
          </div>
        </CardContent>
      </Card>
    </AuthLayout>
  );
}
