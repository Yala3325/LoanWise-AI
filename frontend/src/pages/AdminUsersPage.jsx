import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  RefreshCw,
  ShieldCheck,
  UserCheck,
  Users,
  UserX,
} from 'lucide-react';

import { getAdminUsers, updateUserRole, updateUserStatus } from '@/api';
import { Alert } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useAuth } from '@/context/useAuth';

export default function AdminUsersPage() {
  const { user: currentUser } = useAuth();
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [busyId, setBusyId] = useState(null);

  const loadUsers = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await getAdminUsers();
      setUsers(Array.isArray(data) ? data : []);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          'Unable to load user directory. Administrator permissions are required.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    getAdminUsers()
      .then((data) => {
        if (!active) return;
        setUsers(Array.isArray(data) ? data : []);
        setError('');
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err.response?.data?.detail ||
            'Unable to load user directory. Administrator permissions are required.'
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleToggleRole = async (targetUser) => {
    const nextRole = targetUser.role === 'admin' ? 'user' : 'admin';
    setBusyId(targetUser.id);
    setError('');
    try {
      const updated = await updateUserRole(targetUser.id, nextRole);
      setUsers((prev) =>
        prev.map((item) => (item.id === updated.id ? updated : item))
      );
    } catch (err) {
      setError(err.response?.data?.detail || 'Unable to update user role.');
    } finally {
      setBusyId(null);
    }
  };

  const handleToggleStatus = async (targetUser) => {
    setBusyId(targetUser.id);
    setError('');
    try {
      const updated = await updateUserStatus(
        targetUser.id,
        !targetUser.is_active
      );
      setUsers((prev) =>
        prev.map((item) => (item.id === updated.id ? updated : item))
      );
    } catch (err) {
      setError(err.response?.data?.detail || 'Unable to update user status.');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      <section className="welcome-section">
        <div>
          <p className="eyebrow">ADMINISTRATION</p>
          <h2>User &amp; Role Management</h2>
          <p>
            Manage registered LoanWise AI accounts, roles, and active session access.
          </p>
        </div>

        <Button
          variant="outline"
          onClick={loadUsers}
          disabled={loading}
          className="h-10 px-4 text-xs"
        >
          <RefreshCw className={`h-4 w-4 text-[#F4A261] ${loading ? 'animate-spin' : ''}`} />
          Refresh Users
        </Button>
      </section>

      {error && (
        <Alert variant="error">
          <AlertCircle className="h-4.5 w-4.5 text-[#F4A261] shrink-0 mt-0.5" />
          <span className="text-sm">{error}</span>
        </Alert>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="panel stat-card">
          <div className="stat-top">
            <span>Total Accounts</span>
            <div className="stat-icon orange">
              <Users size={20} />
            </div>
          </div>
          <strong className="stat-value">{users.length}</strong>
          <p>Registered platform users</p>
        </div>

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Administrators</span>
            <div className="stat-icon orange">
              <ShieldCheck size={20} />
            </div>
          </div>
          <strong className="stat-value">
            {users.filter((item) => item.role === 'admin').length}
          </strong>
          <p>Full-access administrative accounts</p>
        </div>

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Active Accounts</span>
            <div className="stat-icon orange">
              <UserCheck size={20} />
            </div>
          </div>
          <strong className="stat-value">
            {users.filter((item) => item.is_active).length}
          </strong>
          <p>Accounts permitted to sign in</p>
        </div>
      </section>

      <section className="panel overflow-hidden">
        <div className="history-card-heading">
          <div>
            <h3>Registered Users</h3>
            <p>Backend-enforced role and account status controls</p>
          </div>
          <Badge>{users.length} Users</Badge>
        </div>

        {loading ? (
          <div className="history-message">
            <RefreshCw className="h-6 w-6 animate-spin text-[#F4A261]" />
            <p>Loading users...</p>
          </div>
        ) : (
          <div className="history-table-wrapper">
            <table className="history-table">
              <thead>
                <tr>
                  <th>User</th>
                  <th>Email</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Predictions</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {users.map((item) => {
                  const isSelf = item.id === currentUser?.id;
                  const isBusy = busyId === item.id;

                  return (
                    <tr key={item.id}>
                      <td>
                        <div className="font-semibold text-[#333333]">
                          {item.full_name}
                          {isSelf && (
                            <span className="ml-2 text-[11px] font-bold text-[#F4A261]">
                              (You)
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="text-[#777777]">{item.email}</td>
                      <td>
                        <Badge variant={item.role === 'admin' ? 'default' : 'soft'}>
                          {item.role === 'admin' ? 'Admin' : 'Normal User'}
                        </Badge>
                      </td>
                      <td>
                        <Badge variant={item.is_active ? 'default' : 'outline'}>
                          {item.is_active ? 'Active' : 'Deactivated'}
                        </Badge>
                      </td>
                      <td className="font-semibold text-[#333333]">
                        {item.prediction_count}
                      </td>
                      <td>
                        <div className="flex items-center gap-2">
                          <Button
                            size="sm"
                            variant="soft"
                            disabled={isSelf || isBusy}
                            onClick={() => handleToggleRole(item)}
                          >
                            {item.role === 'admin' ? 'Make User' : 'Make Admin'}
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={isSelf || isBusy}
                            onClick={() => handleToggleStatus(item)}
                          >
                            {item.is_active ? (
                              <>
                                <UserX className="h-3.5 w-3.5 text-[#F4A261]" />
                                Deactivate
                              </>
                            ) : (
                              <>
                                <UserCheck className="h-3.5 w-3.5 text-[#F4A261]" />
                                Activate
                              </>
                            )}
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
