import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  BrainCircuit,
  LogIn,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  UserPlus,
} from 'lucide-react';

import { getDemoProfiles } from '@/api';
import NewApplication from '@/NewApplication';

export default function GuestDemoPage() {
  const [profiles, setProfiles] = useState([]);
  const [selectedId, setSelectedId] = useState('strong-credit');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    const loadProfiles = async () => {
      try {
        const res = await getDemoProfiles();
        if (!active) return;
        const list = Array.isArray(res?.profiles) ? res.profiles : [];
        setProfiles(list);
        if (list.length > 0) {
          setSelectedId(list[0].id);
        }
      } catch (err) {
        if (!active) return;
        setError(
          err.response?.data?.detail ||
            'Unable to connect to Guest Demo endpoints. Ensure the FastAPI backend is running.'
        );
      } finally {
        if (active) setLoading(false);
      }
    };
    loadProfiles();
    return () => {
      active = false;
    };
  }, []);

  const selectedProfile =
    profiles.find((item) => item.id === selectedId) || profiles[0] || null;

  return (
    <div className="min-h-screen bg-[#FFFDF9] text-[#333333]">
      {/* Demo Top Header */}
      <header className="sticky top-0 z-30 border-b border-[#F3E4D5] bg-[#FFFFFF]/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#D96B27] text-white shadow-sm">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-lg font-extrabold tracking-tight text-[#333333]">
                  LoanWise<span className="text-[#D96B27]">AI</span>
                </span>
                <span className="rounded-full border border-[#D96B27]/40 bg-[#FCE8D5] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#9A430D]">
                  Live Interactive Demo
                </span>
              </div>
              <p className="text-[11px] text-[#777777]">
                Real ML prediction, SHAP &amp; LIME, What-If Simulator, EMI &amp; Stress Tools • Zero account required
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <Link
              to="/login"
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#F3E4D5] bg-white px-4 py-2 text-xs font-bold text-[#333333] hover:border-[#D96B27] hover:bg-[#FFF5EB]"
            >
              <LogIn className="h-3.5 w-3.5 text-[#D96B27]" />
              Sign In
            </Link>
            <Link
              to="/register"
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#D96B27] px-4 py-2 text-xs font-bold text-white hover:bg-[#C0581A]"
            >
              <UserPlus className="h-3.5 w-3.5" />
              Create Account
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        {/* Synthetic Demo Isolation Banner */}
        <section className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-[#F4A261]/60 bg-[#FFF5EB] p-4">
          <div className="flex items-start gap-3">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-[#C85A17]" />
            <div className="text-xs text-[#555555]">
              <p className="font-bold text-[#333333]">
                Isolated Synthetic Sandbox Environment
              </p>
              <p className="mt-0.5 leading-relaxed">
                Every prediction, SHAP waterfall, LIME comparison, and counterfactual simulation runs against the live trained{' '}
                <strong>Calibrated Random Forest (v3.0.0)</strong> model. Demo runs are rate-limited,{' '}
                <strong>never persisted to database history</strong>, and strictly isolated from authenticated user records and administrator dashboards.
              </p>
            </div>
          </div>
        </section>

        {/* Profile Selector */}
        <section className="rounded-2xl border border-[#F3E4D5] bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#C85A17]" />
            <h2 className="text-sm font-bold text-[#333333]">
              Choose a Synthetic Applicant Profile (or customize any field below)
            </h2>
          </div>

          {loading ? (
            <div className="flex items-center gap-2 py-4 text-xs text-[#777777]">
              <RefreshCw className="h-4 w-4 animate-spin text-[#D96B27]" />
              Loading synthetic evaluation profiles...
            </div>
          ) : error ? (
            <div className="flex items-center gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-800">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {profiles.map((profile) => {
                const isSelected = profile.id === selectedProfile?.id;
                return (
                  <button
                    key={profile.id}
                    type="button"
                    onClick={() => setSelectedId(profile.id)}
                    className={`rounded-xl border p-3.5 text-left transition ${
                      isSelected
                        ? 'border-[#D96B27] bg-[#FCE8D5]/80 shadow-xs'
                        : 'border-[#F3E4D5] bg-[#FFFCF8] hover:border-[#F4A261]'
                    }`}
                  >
                    <span className="inline-block rounded-full bg-white px-2 py-0.5 text-[10px] font-bold text-[#9A430D] border border-[#F3E4D5]">
                      {profile.tag}
                    </span>
                    <p className="mt-2 text-xs font-bold text-[#333333]">
                      {profile.title}
                    </p>
                    <p className="mt-1 text-[11px] leading-4 text-[#666666]">
                      {profile.description}
                    </p>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Full Interactive 5-Step Wizard Running in Guest Demo Mode */}
        {selectedProfile && (
          <NewApplication
            key={selectedProfile.id}
            demoMode
            initialValues={selectedProfile.data}
            demoProfileLabel={selectedProfile.title}
          />
        )}
      </main>
    </div>
  );
}
