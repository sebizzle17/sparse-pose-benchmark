import { Component, inject, OnInit } from '@angular/core';
import { ActivatedRoute, Router, RouterLink, RouterLinkActive } from '@angular/router';
import { HttpClient } from '@angular/common/http';
import { FormsModule } from '@angular/forms';
import { CommonModule } from '@angular/common';
import { AuthService } from '@app/services/auth';
import { DATASETS } from '@app/shared/datasets';
import { API_BASE_URL } from '@app/shared/config';

@Component({
  selector: 'app-upload',
  templateUrl: './upload.html',
  styleUrls: ['./upload.scss'],
  imports: [FormsModule, CommonModule, RouterLink, RouterLinkActive],
})
export class Upload implements OnInit {
  private router = inject(Router);
  private http = inject(HttpClient);
  private auth = inject(AuthService);
  private route = inject(ActivatedRoute);
  
  submissions: any[] | null = null;
  showNewSubmissionForm = false;
  existingSubmission: any | null = null;
  selectedResultFile: File | null = null;

  selectedFile: File | null = null;

  datasets = DATASETS;
  
  // Form fields for new submission
  shortName = '';
  version = '';
  fullName = '';
  pubTitle = '';
  pubAuthors = '';
  pubVenue = '';
  pubUrl = '';
  description = '';
  hardware = '';
  parameters = '';
  availability = 'not_available';
  availabilityUrl = '';
  contactEmail = '';

  // Selected files per dataset (keyed by dataset name)
  selectedFiles: Record<string, File | null> = {};

  // Evaluation state flag
  isEvaluating = false;

  config = { eval_tran: false };

  ngOnInit() {
    // Get Submissions of the user
    const submissionId = this.route.snapshot.paramMap.get('id');

    if (submissionId) {
      // URL has specific ID to load submission for editing
      this.showNewSubmissionForm = false;
      this.auth.checkLoginStatus();
      this.http.get<any>(`${API_BASE_URL}/submissions/${submissionId}/continue`, {
      headers: { Authorization: `Bearer ${this.auth.getToken()}` }
    }).subscribe({
      next: (res) => {
        console.log('Loaded submission to continue:', res);
        this.existingSubmission = res;
      },
      error: (err) => {
        console.error('Failed to load submission for continuation:', err);
      }
    });

    } else {
      // No specific ID given; Display all submissions
      this.showNewSubmissionForm = true;
      this.auth.checkLoginStatus();
      this.http.get<any[]>(`${API_BASE_URL}/submissions`, {
        headers: { Authorization: `Bearer ${this.auth.getToken()}` }
      }).subscribe({
        next: (res) => this.submissions = res,
        error: (err) => {
          console.error('Failed to load submissions:', err);
        }
      });
    }
  }

  getSubmissionNamePreview() {
    return `${this.shortName}${this.version ? ' v' + this.version : ''}`;
  }
  getExistingSubmissionDetails() {
    return this.existingSubmission;
  }

  onDatasetFileSelected(dataset: string, event: Event) {
    const input = event.target as HTMLInputElement;
    const file = input?.files && input.files.length > 0 ? input.files[0] : null;

    // only .pt files allowed
    if (file && !file.name.toLowerCase().endsWith('.pt')) {
      alert('Only .pt (PyTorch) files are allowed.');
      input.value = ''; // Clear invalid file
      this.selectedFiles[dataset] = null;
      return;
    }
    this.selectedFiles[dataset] = file;
  }

  hasAnyFileSelected(): boolean {
    return Object.values(this.selectedFiles).some(f => !!f);
  }

  submit() {
    this.auth.checkLoginStatus();
    console.log('Submitting form ...');
    const formData = {
      shortName: this.shortName,
      version: this.version,
      fullName: this.fullName,
      pubTitle: this.pubTitle,
      pubAuthors: this.pubAuthors,
      pubVenue: this.pubVenue,
      pubUrl: this.pubUrl,
      description: this.description,
      hardware: this.hardware,
      parameters: this.parameters,
      availability: this.availability,
      availabilityUrl: this.availabilityUrl,
      status: 'uncompleted',
      contactEmail: this.contactEmail,
    };
    console.log('Form data:', formData);
    this.http.post(`${API_BASE_URL}/submissions`, formData, {
      headers: { Authorization: `Bearer ${this.auth.getToken()}` }
    }).subscribe({
      next: () => {
        console.log('Submission saved.');
        alert('Submission saved successfully!');
        window.location.reload();
      },
      error: (err) => {
        console.error('Submission failed:', err);
      }
    });
  }

  continue(sub: any) {
    this.router.navigate(['/upload', sub.id]);
  }

  delete(sub: any) {
    this.auth.checkLoginStatus();
    if (!confirm(`Are you sure you want to delete submission "${sub.display_name}"?`)) return;

    this.http.delete(`${API_BASE_URL}/submissions/${sub.id}`, {
      headers: { Authorization: `Bearer ${this.auth.getToken()}` }
    }).subscribe({
      next: () => {
        console.log('Submission deleted:', sub.id);
        this.submissions = this.submissions?.filter(s => s.id !== sub.id) || null;
      },
      error: (err) => {
        console.error('Failed to delete submission:', err);
        alert(err.error?.error || 'Failed to delete submission. Maybe you are not logged in anymore?');
      }
    });
  }

  view(sub: any) {
    this.router.navigate(['/submission/', sub.id]);
  }

  copyLink(sub: any) {
    // TODO: Implement copy link logic
    console.log('Copy link for submission:', sub);
  }
  
  onFileSelected(event: Event) {
    const input = event.target as HTMLInputElement;
    if (input.files && input.files.length > 0) {
      this.selectedFile = input.files[0];
    }
  }

  uploadAll() {
    // Guard against double submissions
    if (this.isEvaluating) { return; }
    // Ensure submission is loaded
    if (!this.existingSubmission?.id) {
      alert('No submission loaded. Open a specific submission first.');
      return;
    }

    // Collect selected files mapped to their standardized names
    const formData = new FormData();
    let appended = 0;

    for (const d of this.datasets) {
      const f = this.selectedFiles[d.name];
      if (f) {
        // Enforce standardized filename expected by backend
        formData.append('files', f, d.filename);
        appended++;
      }
    }

    formData.append('config', JSON.stringify(this.config));

    if (appended === 0) {
      alert('Please select at least one dataset file (.pt).');
      this.isEvaluating = false;
      return;
    }
    this.isEvaluating = true;
    alert('Uploading files. Please wait...');
    console.log('Uploading files:', formData.getAll('files'));
    console.log('With config:', formData.get('config'));

    this.auth.checkLoginStatus();
    this.http.post(
      `${API_BASE_URL}/submissions/${this.existingSubmission.id}/upload`,
      formData,
      { headers: { Authorization: `Bearer ${this.auth.getToken()}` } }
    ).subscribe({
      next: (res: any) => {
        this.isEvaluating = false;
        if (res?.redirect) {
          this.router.navigateByUrl(res.redirect);
        } else {
          alert(res?.message || 'Upload completed.');
        }
      },
      error: (err: any) => {
        this.isEvaluating = false;
        console.error('Upload failed:', err);
        alert(err?.error?.error || 'Upload failed.');
      }
    });
  }
}