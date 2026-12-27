import { BrainCircuit, ShieldCheck, Sparkles, Lock } from 'lucide-react';

const COPYRIGHT_YEAR = new Date().getFullYear();

export function AuthLayout({ children, title, subtitle }) {
  return (
    <div className="min-h-screen bg-[#FFFFFF] text-[#333333] flex flex-col lg:flex-row">
      {/* Left Brand Showcase Panel (Desktop) */}
      <div className="hidden lg:flex lg:w-[46%] bg-[#FFF5EB] border-r border-[#F3E4D5] p-12 flex-col justify-between relative overflow-hidden">
        <div className="flex items-center gap-3.5">
          <div className="h-11 w-11 rounded-xl bg-[#F4A261] text-white flex items-center justify-center shadow-sm">
            <BrainCircuit className="h-6 w-6" />
          </div>
          <div>
            <div className="text-xl font-extrabold tracking-tight text-[#333333]">
              LoanWise<span className="text-[#F4A261]">AI</span>
            </div>
            <p className="text-[10px] font-bold tracking-[0.14em] text-[#777777] uppercase">
              Explainable Decision Support
            </p>
          </div>
        </div>

        <div className="max-w-md space-y-6">
          <div className="inline-flex items-center gap-2 rounded-full bg-[#FCE8D5] border border-[#F3E4D5] px-3.5 py-1.5 text-xs font-semibold text-[#333333]">
            <Sparkles className="h-3.5 w-3.5 text-[#C85A17]" />
            Calibrated Random Forest • SHAP • LIME • Fairlearn
          </div>

          <h1 className="text-3xl font-extrabold tracking-tight leading-snug text-[#333333]">
            Transparent, fair, and auditable loan intelligence.
          </h1>

          <p className="text-sm leading-relaxed text-[#666666]">
            Evaluate loan eligibility with calibrated ML predictions, explore
            SHAP waterfalls &amp; LIME comparisons, run counterfactual What-If
            simulations, and stress-test EMI affordability in one unified workspace.
          </p>

          {/* Compact Dashboard Preview Card */}
          <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-4 shadow-[0_6px_20px_rgba(217,107,39,0.08)]">
            <div className="flex items-center justify-between border-b border-[#F3E4D5] pb-2.5">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[#C85A17]">
                Workspace Preview
              </span>
              <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                5-Step XAI Pipeline
              </span>
            </div>
            <div className="mt-3 grid grid-cols-3 gap-2 text-center">
              <div className="rounded-xl bg-[#FFF5EB] p-2.5">
                <p className="text-[10px] text-[#777777]">ML Engine</p>
                <p className="mt-0.5 text-xs font-extrabold text-[#333333]">RF v3.0.0</p>
              </div>
              <div className="rounded-xl bg-[#FCE8D5]/70 p-2.5">
                <p className="text-[10px] text-[#777777]">Explainability</p>
                <p className="mt-0.5 text-xs font-extrabold text-[#333333]">SHAP + LIME</p>
              </div>
              <div className="rounded-xl bg-[#FFF5EB] p-2.5">
                <p className="text-[10px] text-[#777777]">Decision Tools</p>
                <p className="mt-0.5 text-xs font-extrabold text-[#333333]">What-If &amp; EMI</p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 pt-1">
            <div className="flex items-start gap-3 rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-4 shadow-[0_2px_10px_rgba(244,162,97,0.06)]">
              <div className="h-9 w-9 rounded-xl bg-[#FCE8D5] text-[#C85A17] flex items-center justify-center shrink-0">
                <ShieldCheck className="h-5 w-5" />
              </div>
              <div>
                <p className="text-sm font-bold text-[#333333]">
                  Protected Session Security
                </p>
                <p className="text-xs text-[#777777] mt-0.5">
                  Argon2id password hashing, HttpOnly cookie tokens, and CSRF-verified actions.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3 rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-4 shadow-[0_2px_10px_rgba(244,162,97,0.06)]">
              <div className="h-9 w-9 rounded-xl bg-[#FCE8D5] text-[#C85A17] flex items-center justify-center shrink-0">
                <Lock className="h-5 w-5" />
              </div>
              <div>
                <p className="text-sm font-bold text-[#333333]">
                  Private Application History
                </p>
                <p className="text-xs text-[#777777] mt-0.5">
                  Role-based isolation guarantees user records and admin analytics stay separated.
                </p>
              </div>
            </div>
          </div>
        </div>

        <p className="text-xs text-[#777777]">
          LoanWise AI © {COPYRIGHT_YEAR} • Secure Financial Intelligence
        </p>
      </div>

      {/* Right Auth Form Container */}
      <div className="flex-1 flex items-center justify-center p-5 sm:p-8 lg:p-12 bg-[#FFFFFF]">
        <div className="w-full max-w-[440px] space-y-6">
          {/* Mobile Brand Header */}
          <div className="flex items-center justify-center gap-3 lg:hidden">
            <div className="h-10 w-10 rounded-xl bg-[#F4A261] text-white flex items-center justify-center">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div>
              <div className="text-lg font-extrabold tracking-tight text-[#333333]">
                LoanWise<span className="text-[#F4A261]">AI</span>
              </div>
              <p className="text-[10px] font-bold tracking-[0.12em] text-[#777777] uppercase">
                Intelligent Decision System
              </p>
            </div>
          </div>

          {(title || subtitle) && (
            <div className="text-center lg:text-left space-y-1.5">
              {title && (
                <h2 className="text-2xl font-extrabold tracking-tight text-[#333333]">
                  {title}
                </h2>
              )}
              {subtitle && (
                <p className="text-sm text-[#777777]">{subtitle}</p>
              )}
            </div>
          )}

          {children}
        </div>
      </div>
    </div>
  );
}
