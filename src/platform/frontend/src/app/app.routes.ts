import { NgModule } from '@angular/core';
import { RouterModule, Routes } from '@angular/router';
import { Home } from './pages/home/home';
import { Scoreboard } from './pages/scoreboard/scoreboard';
import { Upload } from './pages/upload/upload';
import { Download } from './pages/download/download';
import { About } from './pages/about/about';
import { Login } from './pages/login/login';
import { AuthGuard } from './services/auth-guard';
import { SubmissionDetail } from './pages/submission-detail/submission-detail';

export const routes: Routes = [
  { path: '', redirectTo: 'home', pathMatch: 'full' },
  { path: 'home', component: Home },
  { path: 'scoreboard', redirectTo: 'scoreboard/amass', pathMatch: 'full' },
  { path: 'scoreboard/:dataset', component: Scoreboard },
  { path: 'upload', component: Upload, canActivate: [AuthGuard] },
  { path: 'upload/:id', component: Upload, canActivate: [AuthGuard] },
  { path: 'submission/:id', component: SubmissionDetail, canActivate: [AuthGuard] },
  { path: 'download', component: Download, canActivate: [AuthGuard] },
  { path: 'about', component: About },
  { path: 'login', component: Login },
  { path: '**', redirectTo: 'home' }, // fallback to home
];

@NgModule({
  imports: [RouterModule.forRoot(routes)],
  exports: [RouterModule]
})
export class AppRoutingModule {}