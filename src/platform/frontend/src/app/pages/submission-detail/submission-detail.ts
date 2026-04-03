import { Component, OnInit, AfterViewInit, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { ActivatedRoute } from '@angular/router';
import { DecimalPipe, KeyValuePipe, NgStyle } from '@angular/common';
import { firstValueFrom } from 'rxjs';
import { AuthService } from '@app/services/auth';
import { DATASET_REALNAME } from '@app/shared/datasets';
import Plotly from 'plotly.js-dist-min';
import { cellStyleFromRows } from '@app/shared/heatmap';
import { API_BASE_URL } from '@app/shared/config';
// npm i plotly.js-dist-min
// npm i --save-dev @types/plotly.js-dist-min

interface SubmissionRow {
  id: number;
  user_id?: number;
  display_name?: string;
  short_name?: string;
  version?: string;
  full_name?: string;
  pub_title?: string;
  pub_authors?: string;
  pub_venue?: string;
  pub_url?: string;
  description?: string;
  hardware?: string;
  parameters?: string;
  availability?: string;
  availability_url?: string;
  contact_email?: string;
  status?: string;
}

interface SequenceRow {
  sequenceId: number;
  angle_mean: number | null; angle_std: number | null;
  sip_mean: number | null; sip_std: number | null;
  joint_pos_mean: number | null; joint_pos_std: number | null;
  foot_pen_mean: number | null; foot_pen_std: number | null;
  foot_sliding_mean: number | null; foot_sliding_std: number | null;
  mpjve_mean: number | null; mpjve_std: number | null;
  jitter_mean: number | null; jitter_std: number | null;
  abs_jitter_mean: number | null; abs_jitter_std: number | null;
  drift_mean: number | null; drift_std: number | null;
  trans_2m_mean: number | null; trans_2m_std: number | null;
  trans_5m_mean: number | null; trans_5m_std: number | null;
}

interface SequenceDatasetTable {
  name: string;
  rows: SequenceRow[];
}

@Component({
  selector: 'app-submission-detail',
  imports: [DecimalPipe, NgStyle, KeyValuePipe],
  templateUrl: './submission-detail.html',
  styleUrl: './submission-detail.scss'
})
export class SubmissionDetail implements OnInit, AfterViewInit {
  private http = inject(HttpClient);
  private route = inject(ActivatedRoute);
  private auth = inject(AuthService);
  
  DATASET_REALNAME = DATASET_REALNAME;

  CONFIG_LABELS: Record<string, string> = {
    eval_tran: 'Evaluate Translation',
  };

  loading = true;
  error: string | null = null;
  submission: SubmissionRow | null = null;
  sequenceDatasets: SequenceDatasetTable[] = [];
  private evaluation: any = null;
  config: any = null;

  cellStyle = (rows: any[], key: string, value: number | null) =>
    cellStyleFromRows(rows, key, value, /*invert=*/true);
  cellStyleFromRows = cellStyleFromRows;

  configLabel(key: unknown): string {
    const k = String(key);
    return this.CONFIG_LABELS[k] ?? k;
  }

  METRICS = [
    { key: 'angle',        mean: 'angle_mean',        std: 'angle_std',        label: 'Angle' },
    { key: 'sip',          mean: 'sip_mean',          std: 'sip_std',          label: 'SIP' },
    { key: 'joint_pos',    mean: 'joint_pos_mean',    std: 'joint_pos_std',    label: 'Joint Pos.' },
    { key: 'foot_pen',     mean: 'foot_pen_mean',     std: 'foot_pen_std',     label: 'Foot Pen.' },
    { key: 'foot_sliding', mean: 'foot_sliding_mean', std: 'foot_sliding_std', label: 'Foot Sliding' },
    { key: 'mpjve',        mean: 'mpjve_mean',        std: 'mpjve_std',        label: 'MPJVE' },
    { key: 'jitter',       mean: 'jitter_mean',       std: 'jitter_std',       label: 'Jitter' },
    { key: 'abs_jitter',   mean: 'abs_jitter_mean',   std: 'abs_jitter_std',   label: 'Abs. Jitter' },
    { key: 'drift',        mean: 'drift_mean',        std: 'drift_std',        label: 'Drift' },
    { key: 'trans_2m', mean: 'trans_2m_mean', std: 'trans_2m_std', label: 'Translation (2m)' },
    { key: 'trans_5m', mean: 'trans_5m_mean', std: 'trans_5m_std', label: 'Translation (5m)' },
  ];

  ngOnInit(): void {
    const id = this.route.snapshot.paramMap.get('id');
    if (!id) {
      this.loading = false;
      this.error = 'Missing submission id.';
      return;
    }
    // Load submission info, evaluation, and config in parallel
    Promise.all([
      this.loadSubmission(id),
      this.loadSequenceMetrics(id),
      this.loadConfig(id),
    ])
      .then(() => {
        this.loading = false;
      })
      .catch((e) => {
        console.error(e);
        this.error = 'Failed to load submission.';
        this.loading = false;
      });
  }

  ngAfterViewInit(): void {
    if (this.sequenceDatasets && this.sequenceDatasets.length) {
      setTimeout(() => this.renderAllMetricPlots(), 0);
    }
  }

  private async loadSubmission(id: string): Promise<void> {
    const url = `${API_BASE_URL}/submissions/${id}`;
    const data = await firstValueFrom(this.http.get<SubmissionRow>(url));
    this.submission = data || null;
  }

  private async loadSequenceMetrics(id: string): Promise<void> {
    console.log('Loading sequence metrics for submission:', id);
    const url = `${API_BASE_URL}/submissions/${id}/evaluation`;
    const evaluation: any = await firstValueFrom(this.http.get<any>(url));
    this.evaluation = evaluation;
    this.sequenceDatasets = this.buildSequenceDatasets(evaluation);
    console.log('Loaded sequence datasets:', this.sequenceDatasets);
    setTimeout(() => this.renderAllMetricPlots(), 0);
  }

  private async loadConfig(id: string): Promise<void> {
    const url = `${API_BASE_URL}/submissions/${id}/config`;
    const data = await firstValueFrom(this.http.get<any>(url));
    this.config = data || null;
  }

  private buildSequenceDatasets(evaluation: any): SequenceDatasetTable[] {
    const out: SequenceDatasetTable[] = [];
    const seq = evaluation?.sequence_metrics || {};

    for (const datasetName of Object.keys(seq)) {
      const sequences = seq[datasetName] || {};
      const rows: SequenceRow[] = Object.keys(sequences)
        .map((k) => Number(k))
        .sort((a, b) => a - b)
        .map((sequenceId) => {
          const m = sequences[sequenceId] || {};
          const row: SequenceRow = {
            sequenceId,
            angle_mean: nullishNum(m.angle_mean), angle_std: nullishNum(m.angle_std),
            sip_mean: nullishNum(m.sip_mean), sip_std: nullishNum(m.sip_std),
            joint_pos_mean: nullishNum(m.joint_pos_mean), joint_pos_std: nullishNum(m.joint_pos_std),
            foot_pen_mean: nullishNum(m.foot_pen_mean), foot_pen_std: nullishNum(m.foot_pen_std),
            foot_sliding_mean: nullishNum(m.foot_sliding_mean), foot_sliding_std: nullishNum(m.foot_sliding_std),
            mpjve_mean: nullishNum(m.mpjve_mean), mpjve_std: nullishNum(m.mpjve_std),
            jitter_mean: nullishNum(m.jitter_mean), jitter_std: nullishNum(m.jitter_std),
            abs_jitter_mean: nullishNum(m.abs_jitter_mean), abs_jitter_std: nullishNum(m.abs_jitter_std),
            drift_mean: nullishNum(m.drift_mean), drift_std: nullishNum(m.drift_std),
            trans_2m_mean: nullishNum(m.trans_2m_mean), trans_2m_std: nullishNum(m.trans_2m_std),
            trans_5m_mean: nullishNum(m.trans_5m_mean), trans_5m_std: nullishNum(m.trans_5m_std),
          };
          return row;
        });

      // Prepend the OVERALL row 
      const ov = evaluation?.overall?.[datasetName];
      if (ov) {
        const overallRow: SequenceRow = {
          sequenceId: -1, // will be displayed as "OVERALL" in the UI later
          angle_mean: nullishNum(ov.angle), angle_std: null,
          sip_mean: nullishNum(ov.sip), sip_std: null,
          joint_pos_mean: nullishNum(ov.joint_pos), joint_pos_std: null,
          foot_pen_mean: nullishNum(ov.foot_pen), foot_pen_std: null,
          foot_sliding_mean: nullishNum(ov.foot_sliding), foot_sliding_std: null,
          mpjve_mean: nullishNum(ov.mpjve), mpjve_std: null,
          jitter_mean: nullishNum(ov.jitter), jitter_std: null,
          abs_jitter_mean: nullishNum(ov.abs_jitter), abs_jitter_std: null,
          drift_mean: nullishNum(ov.drift), drift_std: null,
          trans_2m_mean: nullishNum(ov.trans_2m), trans_2m_std: null,
          trans_5m_mean: nullishNum(ov.trans_5m), trans_5m_std: null,
        };
        rows.unshift(overallRow);
      }

      out.push({ name: datasetName, rows });
    }

    return out;

    function nullishNum(x: any): number | null {
      return typeof x === 'number' ? x : null;
    }
  }

  /** VISUALIZATION  **/
  /** Returns dataset table by name */
  private datasetByName(name: string): SequenceDatasetTable | undefined {
    return this.sequenceDatasets.find(d => d.name === name);
  }

  /** Build series for a dataset and metric */
  private seriesFor(ds: SequenceDatasetTable, meanKey: string, stdKey: string): { x: number[]; y: number[]; err: number[] } {
    const x: number[] = [];
    const y: number[] = [];
    const err: number[] = [];
    for (const row of ds.rows) {
      const meanVal = (row as any)[meanKey];
      const stdVal = (row as any)[stdKey];
      if (typeof meanVal === 'number') {
        x.push(row.sequenceId);
        y.push(meanVal);
        err.push(typeof stdVal === 'number' ? Math.sqrt(stdVal) : 0);
      }
    }
    return { x, y, err };
  }

  private overallValueFor(datasetName: string, metricKey: string, evaluation: any): number | null {
    if (!evaluation || !evaluation.overall || !evaluation.overall[datasetName]) return null;
    const val = evaluation.overall[datasetName][metricKey];
    return typeof val === 'number' ? val : null;
  }

  /** Render a single metric plot for a given dataset into a target element or element id */
  renderMetricPlot(target: string | HTMLElement, datasetName: string, metricKey: string): void {
    const ds = this.datasetByName(datasetName);
    if (!ds) return;
    const m = this.METRICS.find(mm => mm.key === metricKey);
    if (!m) return;
    const el = typeof target === 'string' ? document.getElementById(target) : target;
    if (!el) return;
    const { x, y, err } = this.seriesFor(ds, m.mean, m.std);
    const meanOverall = this.overallValueFor(ds.name, m.key, this.evaluation);
    const trace: Partial<Plotly.PlotData> = {
      x, y,
      type: 'scatter',
      mode: 'markers',
      error_y: { type: 'data', array: err, visible: true },
      name: m.label,
    };
    const data: Partial<Plotly.PlotData>[] = [trace];
    if (meanOverall !== null) {
      data.push({
        x: [Math.min(...x), Math.max(...x)],
        y: [meanOverall, meanOverall],
        type: 'scatter',
        mode: 'lines',
        line: { color: 'red' },
        name: `${m.label} Overall`,
        hoverinfo: 'skip',
      });
    }
    const layout: Partial<Plotly.Layout> = {
      margin: { l: 50, r: 10, t: 10, b: 40 },
      xaxis: { title: { text: 'Sequence' } },
      yaxis: { title: { text: m.label }, autorange: true },
      showlegend: false,
    };
    Plotly.react(el as any, data as any, layout as any, { responsive: true });
  }

  /** Render all metric plots for all datasets (expects container ids `plot-<ds>-<metric>`). */
  renderAllMetricPlots(): void {
    for (const ds of this.sequenceDatasets) {
      for (const m of this.METRICS) {
        const id = `plot-${ds.name}-${m.key}`;
        this.renderMetricPlot(id, ds.name, m.key);
      }
    }
  }


  async downloadAllFiles(): Promise<void> {
    const id = this.route.snapshot.paramMap.get('id');
    if (!id) return;
    const url = `${API_BASE_URL}/submissions/${id}/download`;
    try {
      const blob = await firstValueFrom(this.http.get(url, {
        responseType: 'blob',
        headers: { Authorization: `Bearer ${this.auth.getToken()}` }
      }));
      if (!blob) return;
      const a = document.createElement('a');
      const fileName = `submission_${id}.zip`;
      a.href = URL.createObjectURL(blob);
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 0);
    } catch (err) {
      console.error('Download failed:', err);
      alert('Failed to download files.');
    }
  }
}
