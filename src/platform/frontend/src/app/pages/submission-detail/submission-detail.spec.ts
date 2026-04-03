import { ComponentFixture, TestBed } from '@angular/core/testing';

import { SubmissionDetail } from './submission-detail';

describe('SubmissionDetail', () => {
  let component: SubmissionDetail;
  let fixture: ComponentFixture<SubmissionDetail>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [SubmissionDetail]
    })
    .compileComponents();

    fixture = TestBed.createComponent(SubmissionDetail);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
