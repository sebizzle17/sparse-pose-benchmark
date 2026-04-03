import { Component, inject } from '@angular/core';
import { Router } from '@angular/router';
import { provideHttpClient } from '@angular/common/http';
import { HttpClient } from '@angular/common/http';
import { FormsModule } from '@angular/forms';
import { AuthService } from '@app/services/auth';
import { API_BASE_URL } from '@app/shared/config';

@Component({
  selector: 'app-login',
  templateUrl: './login.html',
  styleUrls: ['./login.scss'],
  standalone: true,
  imports: [FormsModule],
})

export class Login {
  loginEmail = '';
  loginPassword = '';
  registerEmail = '';
  registerPassword = '';
  confirmPassword = '';

  private http = inject(HttpClient);
  private router = inject(Router);
  private authService = inject(AuthService);

  login() {
    this.http.post<any>(`${API_BASE_URL}/login`, {
      email: this.loginEmail,
      password: this.loginPassword
    }).subscribe({
      next: res => {
        this.authService.login(res.token);
        console.log('Login of ', this.loginEmail, ' successful.');
        alert('Login successful');
        this.router.navigate(['/download']);
      },
      error: err => {
        console.error('Login error', err); 
        alert('Login failed')
      }
    });
  }

  register() {
    if (this.registerPassword !== this.confirmPassword) {
      alert('Passwords do not match.');
      return;
    }

    this.http.post<any>(`${API_BASE_URL}/register`, {
      email: this.registerEmail,
      password: this.registerPassword
    }).subscribe({
      next: res => alert('Registration successful, please log in.'),
      error: err => alert('Registration failed. Please check your email (example@example.com) and password (minimum 6 characters).')
    });
  }
}