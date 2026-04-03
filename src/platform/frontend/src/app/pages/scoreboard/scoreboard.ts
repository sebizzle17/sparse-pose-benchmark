import { Component, inject, OnInit } from '@angular/core';
import { Router, ActivatedRoute, RouterLink, RouterLinkActive } from '@angular/router';
import { HttpClient } from '@angular/common/http';
import { DecimalPipe, NgStyle } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { cellStyleFromRows } from '@app/shared/heatmap';
import { API_BASE_URL } from '@app/shared/config';

@Component({
  selector: 'app-scoreboard',
  imports: [RouterLink, DecimalPipe, NgStyle, FormsModule],
  templateUrl: './scoreboard.html',
  styleUrls: ['./scoreboard.scss']
})
export class Scoreboard implements OnInit {
  private http = inject(HttpClient);
  private router = inject(Router);
  private route = inject(ActivatedRoute);
  metrics = ["Angle", "SIP", "Joint Pos.", "Foot pen.", "Foot sliding", "MPJVE", "Jitter", "Abs. Jitter", "Drift", "Translation (2m)", "Translation (5m)"];
  metricKeys = ['angle','sip','joint_pos','foot_pen','foot_sliding','mpjve','jitter', 'abs_jitter','drift','trans_2m','trans_5m'];
  scores: { id: number; display_name: string; results: (number | null)[]; resultObj: Record<string, number | null> }[] = [];
  scoreRowsForHeatmap: Array<Record<string, number | null>> = [];
  cellStyleFromRows = cellStyleFromRows;

  datasets = ["amass", "totalcapture", "uip_db", "hidden", "gip"];
  selectedDataset = 'amass';

  ngOnInit(): void {
    this.route.paramMap.subscribe(params => {
      const datasetParam = params.get('dataset');
      console.log('got dataset from url: ', datasetParam);
      if (datasetParam && this.datasets.includes(datasetParam)) {
        this.selectedDataset = datasetParam;
      }
      else if (!datasetParam) {
        this.selectedDataset = this.route.snapshot.paramMap.get('dataset') ?? 'amass';
        console.log('datasetparam=null, set selectedDataset to ', this.selectedDataset);
      }
      else {
        console.warn('Unknown dataset:', datasetParam);
        this.router.navigate(['/scoreboard', 'amass'], { replaceUrl: true });
      }
      this.load();
    });
  }

  load(): void {
    this.http.get<any[]>(`${API_BASE_URL}/scoreboard/${this.selectedDataset}`).subscribe({
      next: (rows) => {
        this.scores = (rows || []).map((r: any) => {
          const resultObj: Record<string, number | null> = {
            angle: r.angle ?? null,
            sip: r.sip ?? null,
            joint_pos: r.joint_pos ?? null,
            jitter: r.jitter ?? null,
            abs_jitter: r.abs_jitter ?? null,
            drift: r.drift ?? null,
            foot_pen: r.foot_pen ?? null,
            foot_sliding: r.foot_sliding ?? null,
            mpjve: r.mpjve ?? null,
            trans_2m: r.trans_2m ?? null,
            trans_5m: r.trans_5m ?? null,
          };
          return {
            id: r.submission_id,
            display_name: r.display_name,
            results: [
              resultObj['angle'],
              resultObj['sip'],
              resultObj['joint_pos'],
              resultObj['foot_pen'],
              resultObj['foot_sliding'],
              resultObj['mpjve'],
              resultObj['jitter'],
              resultObj['abs_jitter'],
              resultObj['drift'],
              resultObj['trans_2m'],
              resultObj['trans_5m'],
            ],
            resultObj,
          };
        });
        this.scoreRowsForHeatmap = this.scores.map(s => s.resultObj);
      },
      error: (err) => {
        console.error('Failed to load scoreboard:', err);
        // Leave an empty list but give quick feedback
        alert('Failed to load scoreboard.');
      },
    });
  }

  isColumnMin(key: string, value: number | null): boolean {
    if (value === null) return false;
    const vals = this.scoreRowsForHeatmap
      .map(r => r[key])
      .filter(v => v !== null) as number[];
    if (vals.length === 0) return false;
    const min = Math.min(...vals);
    return value === min;
  }

  onDatasetClick(dataset: string): void {
    this.selectedDataset = dataset;
    this.router.navigate(['/scoreboard', dataset], { replaceUrl: true });
    this.load();
  }
}
