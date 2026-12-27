import { useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, FileDown, Loader2 } from 'lucide-react';

export default function DownloadReport({
  result,
  applicationData,
  user = null,
  simulationResult = null,
  emiSummary = null,
  stressSummary = null,
  shapChartRef = null,
  simChartRef = null,
  className = '',
}) {
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');
  const [lastFilename, setLastFilename] = useState('');
  const isGeneratingRef = useRef(false);

  const canDownload = Boolean(result && applicationData);

  const handleDownload = async () => {
    if (isGeneratingRef.current || generating) return;
    if (!canDownload) {
      setError('Prediction result or applicant details are missing.');
      return;
    }

    isGeneratingRef.current = true;
    setGenerating(true);
    setError('');

    try {
      const [{ exportChartToPng }, { downloadLoanReportPdf }] = await Promise.all([
        import('../utils/chartExport'),
        import('../utils/generateLoanReport'),
      ]);

      const [shapChart, simChart] = await Promise.all([
        exportChartToPng(shapChartRef?.current),
        exportChartToPng(simChartRef?.current),
      ]);

      const authorizedUser = user
        ? {
            full_name: user.full_name || '',
            email: user.email || '',
          }
        : null;

      const generated = downloadLoanReportPdf({
        result,
        applicationData,
        user: authorizedUser,
        simulationResult,
        emiSummary,
        stressSummary,
        chartImages: {
          shapChart,
          simChart,
        },
      });

      setLastFilename(generated.filename);
    } catch (err) {
      setError(
        err?.message ||
          'Unable to generate the PDF report right now. Please try again.'
      );
    } finally {
      isGeneratingRef.current = false;
      setGenerating(false);
    }
  };

  return (
    <div
      className={`rounded-2xl border border-[#CBD5E1] bg-[#FFFFFF] p-5 shadow-xs ${className}`}
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h3 className="text-base font-bold text-[#0F294A]">
            Download Assessment Report
          </h3>
          <p className="mt-1 text-xs text-[#64748B]">
            Export a 3-page A4 banking-style PDF containing your prediction summary,
            SHAP explainability charts, and personalized improvement analysis.
          </p>
          {lastFilename && !error && (
            <p className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              Downloaded: {lastFilename}
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={handleDownload}
          disabled={!canDownload || generating}
          aria-busy={generating}
          className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#0F294A] px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#1E4E8C] disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
        >
          {generating ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Generating PDF Report...
            </>
          ) : (
            <>
              <FileDown className="h-4 w-4" />
              Download PDF Report
            </>
          )}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="mt-3 flex items-center gap-2 rounded-xl border border-red-300 bg-red-50 p-3 text-xs font-medium text-red-700"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
