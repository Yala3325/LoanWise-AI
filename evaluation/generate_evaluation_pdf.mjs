import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

const { jsPDF } = require(path.join(ROOT, 'frontend', 'node_modules', 'jspdf', 'dist', 'jspdf.umd.min.js'));
const autoTable = require(path.join(ROOT, 'frontend', 'node_modules', 'jspdf-autotable', 'dist', 'jspdf.plugin.autotable.min.js')).default ||
  require(path.join(ROOT, 'frontend', 'node_modules', 'jspdf-autotable', 'dist', 'jspdf.plugin.autotable.min.js'));

import {
  DEJAVU_SANS_BOLD_BASE64,
  DEJAVU_SANS_REGULAR_BASE64,
} from '../frontend/src/assets/fonts/dejavuFonts.js';

const RESULTS_DIR = path.join(__dirname, 'results');
const CHARTS_DIR = path.join(__dirname, 'charts');

const readJson = (name) => JSON.parse(fs.readFileSync(path.join(RESULTS_DIR, name), 'utf8'));

function addChartIfPresent(doc, title, filename, y) {
  const fullPath = path.join(CHARTS_DIR, filename);
  if (!fs.existsSync(fullPath)) return y;
  if (y + 92 > 278) {
    doc.addPage();
    y = 22;
  }
  doc.setFont('DejaVuSans', 'bold');
  doc.setFontSize(10);
  doc.setTextColor(15, 41, 74);
  doc.text(title, 14, y);
  y += 4;
  const imgB64 = fs.readFileSync(fullPath).toString('base64');
  doc.addImage(`data:image/png;base64,${imgB64}`, 'PNG', 14, y, 182, 82);
  return y + 88;
}

function main() {
  const mlDetails = readJson('model_eval_details.json');
  const compList = readJson('model_comparison.json');
  const xaiVal = readJson('explainability_validation.json');
  const fairVal = readJson('fairness_evaluation.json');
  const recCf = readJson('counterfactual_rec_audit.json');
  const perf = readJson('performance_benchmark.json');
  const e2e = readJson('e2e_playwright_audit.json');
  const testSum = readJson('test_summary.json');

  const ind = mlDetails.splits.independent_test;

  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  doc.addFileToVFS('DejaVuSans.ttf', DEJAVU_SANS_REGULAR_BASE64);
  doc.addFont('DejaVuSans.ttf', 'DejaVuSans', 'normal');
  doc.addFileToVFS('DejaVuSans-Bold.ttf', DEJAVU_SANS_BOLD_BASE64);
  doc.addFont('DejaVuSans-Bold.ttf', 'DejaVuSans', 'bold');
  doc.setFont('DejaVuSans', 'normal');

  // Cover Header
  doc.setFillColor(15, 41, 74);
  doc.rect(0, 0, 210, 32, 'F');
  doc.setFont('DejaVuSans', 'bold');
  doc.setFontSize(16);
  doc.setTextColor(255, 255, 255);
  doc.text('LoanWise-XAI — Independent Technical Evaluation Report', 14, 15);
  doc.setFont('DejaVuSans', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(203, 213, 225);
  doc.text('Audit Date: 2026-12-27 | Active Model: Calibrated Random Forest (v3.0.0) | Evidence-Based QA & ML Audit', 14, 24);

  let y = 40;
  doc.setFont('DejaVuSans', 'bold');
  doc.setFontSize(12);
  doc.setTextColor(15, 41, 74);
  doc.text('1. Executive Summary & Verification Metrics', 14, y);
  y += 4;

  autoTable(doc, {
    startY: y,
    margin: { left: 14, right: 14 },
    styles: { font: 'DejaVuSans', fontSize: 8.2, cellPadding: 2.2 },
    headStyles: { fillColor: [15, 41, 74], textColor: 255, fontStyle: 'bold' },
    head: [['Audit Metric', 'Observed Experimental Result']],
    body: [
      ['Independent Test Accuracy (n=854)', `${(ind.accuracy * 100).toFixed(2)}% (95% CI: ${ind.accuracy_95ci[0]}–${ind.accuracy_95ci[1]})`],
      ['Precision / Recall / F1 / ROC-AUC', `${(ind.precision * 100).toFixed(2)}% / ${(ind.recall * 100).toFixed(2)}% / ${(ind.f1_score * 100).toFixed(2)}% / ${ind.roc_auc}`],
      ['Calibration (Brier / Log Loss)', `${ind.brier_score} / ${ind.log_loss} (TP=${ind.tp}, TN=${ind.tn}, FP=${ind.fp}, FN=${ind.fn})`],
      ['TreeSHAP vs LIME Validation', `SHAP additivity error = ${xaiVal.shap_validation.max_additivity_error_vs_base_estimator_prob}; LIME mean R² = ${xaiVal.lime_validation.surrogate_r2_mean}`],
      ['Fairlearn Gaps (n=854)', `Edu DPD=${fairVal.attribute_summaries.education.demographic_parity_difference}, Inc DPD=${fairVal.attribute_summaries.income_group.demographic_parity_difference}, EOD=0.0`],
      ['Latency (Warm Predict / Expl / Rec)', `${perf.benchmarks[2].mean_ms} ms / ${perf.benchmarks[3].mean_ms} ms / ${perf.benchmarks[4].mean_ms} ms`],
      ['Automated Test Suites', `Pytest: ${testSum.pytest_combined.summary_line} | Frontend Node: ${testSum.frontend_node_tests.pass_count}/${testSum.frontend_node_tests.pass_count + testSum.frontend_node_tests.fail_count}`],
      ['Playwright Edge E2E Audit', `17/18 checks passed (BUG-001 caught); 7/7 viewports 0px overflow; PDF: ${(e2e.checks.pdf_downloaded_bytes / 1048576).toFixed(2)} MB`],
      ['Overall Weighted Project Score', '7.79 / 10 (77.94 / 100) — 100% category weight assessed; 3 tool checks blocked'],
    ],
  });
  y = doc.lastAutoTable.finalY + 8;

  // Model Comparison Table
  doc.setFont('DejaVuSans', 'bold');
  doc.setFontSize(12);
  doc.setTextColor(15, 41, 74);
  doc.text('2. Multi-Model Benchmark (5-Fold Leakage-Free CV + Test Split)', 14, y);
  y += 4;

  autoTable(doc, {
    startY: y,
    margin: { left: 14, right: 14 },
    styles: { font: 'DejaVuSans', fontSize: 7.8, cellPadding: 2.0 },
    headStyles: { fillColor: [30, 78, 140], textColor: 255, fontStyle: 'bold' },
    head: [['Model', 'Accuracy', 'F1-Score', 'ROC-AUC', 'Brier', 'CV F1 Mean', 'Latency (ms)']],
    body: compList.map((m) => [
      m.model,
      m.accuracy !== null ? m.accuracy.toFixed(4) : 'BLOCKED',
      m.f1_score !== null ? m.f1_score.toFixed(4) : '—',
      m.roc_auc !== null ? m.roc_auc.toFixed(4) : '—',
      m.brier_score !== null ? m.brier_score.toFixed(4) : '—',
      m.cv_f1_mean !== null ? m.cv_f1_mean.toFixed(4) : '—',
      m.latency_mean_ms !== null ? `${m.latency_mean_ms}` : '—',
    ]),
  });
  y = doc.lastAutoTable.finalY + 8;

  // Charts Page
  doc.addPage();
  y = 20;
  y = addChartIfPresent(doc, 'Figure 1: Independent Test Confusion Matrix', 'confusion_matrix.png', y);
  y = addChartIfPresent(doc, 'Figure 2: ROC Curve (Independent Test Set)', 'roc_curve.png', y);
  y = addChartIfPresent(doc, 'Figure 3: Multi-Model Benchmark Comparison', 'model_comparison.png', y);
  y = addChartIfPresent(doc, 'Figure 4: Global SHAP vs Permutation Importance', 'feature_importance.png', y);
  y = addChartIfPresent(doc, 'Figure 5: Fairlearn Subgroup Selection & FPR Audit', 'fairness_analysis.png', y);

  // Page numbering footer
  const pages = doc.getNumberOfPages();
  for (let i = 1; i <= pages; i += 1) {
    doc.setPage(i);
    doc.setFont('DejaVuSans', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(100, 116, 139);
    doc.text(`LoanWise-XAI Independent Technical Audit • Non-Promotional Evidence Report`, 14, 290);
    doc.text(`Page ${i} of ${pages}`, 196, 290, { align: 'right' });
  }

  const outPath = path.join(__dirname, 'FINAL_EVALUATION_REPORT.pdf');
  const buf = Buffer.from(doc.output('arraybuffer'));
  fs.writeFileSync(outPath, buf);
  console.log(`Generated ${outPath} (${buf.length} bytes, ${pages} pages).`);
}

main();
