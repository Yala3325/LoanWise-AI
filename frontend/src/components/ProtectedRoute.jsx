import { Navigate, useLocation } from 'react-router-dom';
import { Loader2, ShieldAlert } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { Button } from '@/components/ui/button';

export function ProtectedRoute({ children, requireAdmin = false }) {
  const { isAuthenticated, isAdmin, loading } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <div className="min-h-screen bg-[#FFFFFF] flex flex-col items-center justify-center gap-3 text-[#333333]">
        <div className="h-12 w-12 rounded-2xl bg-[#FCE8D5] flex items-center justify-center">
          <Loader2 className="h-6 w-6 animate-spin text-[#F4A261]" />
        </div>
        <p className="text-sm font-medium text-[#777777]">
          Verifying your LoanWise AI session...
        </p>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  if (requireAdmin && !isAdmin) {
    return (
      <div className="min-h-[60vh] flex items-center justify-center p-6">
        <div className="max-w-md w-full rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-8 text-center shadow-sm space-y-4">
          <div className="mx-auto h-12 w-12 rounded-2xl bg-[#FCE8D5] text-[#F4A261] flex items-center justify-center">
            <ShieldAlert className="h-6 w-6" />
          </div>
          <h2 className="text-xl font-bold text-[#333333]">
            Administrator Access Required
          </h2>
          <p className="text-sm text-[#777777]">
            You do not have permission to access this administrative section.
          </p>
          <Button variant="soft" onClick={() => window.history.back()}>
            Go Back
          </Button>
        </div>
      </div>
    );
  }

  return children;
}
