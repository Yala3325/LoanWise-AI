import {
  useCallback,
  useEffect,
  useMemo,
  useState,
} from 'react';
import {
  getSessionStatus,
  loginUser,
  logoutUser,
  registerUnauthorizedHandler,
  registerUser,
  setCsrfToken,
} from '@/api';
import { AuthContext } from '@/context/useAuth';

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  const clearSession = useCallback(() => {
    setCsrfToken(null);
    setUser(null);
  }, []);

  const fetchSessionState = useCallback(async () => {
    const data = await getSessionStatus();
    if (data?.authenticated && data?.user) {
      if (data.csrf_token) {
        setCsrfToken(data.csrf_token);
      }
      return data.user;
    }
    setCsrfToken(null);
    return null;
  }, []);

  const refreshUser = useCallback(async () => {
    try {
      const nextUser = await fetchSessionState();
      setUser(nextUser);
      return nextUser;
    } catch {
      clearSession();
      return null;
    } finally {
      setLoading(false);
    }
  }, [clearSession, fetchSessionState]);

  useEffect(() => {
    let active = true;
    registerUnauthorizedHandler(clearSession);
    fetchSessionState()
      .then((nextUser) => {
        if (!active) return;
        setUser(nextUser);
      })
      .catch(() => {
        if (!active) return;
        clearSession();
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [clearSession, fetchSessionState]);

  const login = useCallback(async (credentials) => {
    const data = await loginUser(credentials);
    if (data.csrf_token) {
      setCsrfToken(data.csrf_token);
    }
    setUser(data.user || null);
    return data;
  }, []);

  const register = useCallback(async (payload) => {
    const data = await registerUser(payload);
    if (data.csrf_token) {
      setCsrfToken(data.csrf_token);
    }
    setUser(data.user || null);
    return data;
  }, []);

  const logout = useCallback(async () => {
    try {
      await logoutUser();
    } finally {
      clearSession();
    }
  }, [clearSession]);

  const value = useMemo(
    () => ({
      user,
      loading,
      isAuthenticated: Boolean(user),
      isAdmin: user?.role === 'admin',
      login,
      register,
      logout,
      refreshUser,
    }),
    [user, loading, login, register, logout, refreshUser]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
