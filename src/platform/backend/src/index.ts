import archiver from 'archiver';
import fs from 'fs';
import { spawn } from 'child_process';
import multer from 'multer';
const upload = multer({ dest: './uploads' });
// npm install express dotenv jsonwebtoken bcrypt sqlite3 cors helmet hpp express-rate-limit express-validator multer archiver
// npm install --save-dev @types/express @types/dotenv @types/jsonwebtoken @types/bcrypt @types/sqlite3 @types/cors @types/helmet @types/hpp @types/express-rate-limit @types/express-validator @types/multer @types/archiver

import helmet from 'helmet';
import rateLimit from 'express-rate-limit';
import hpp from 'hpp';
import { body, validationResult } from 'express-validator';

import express, { Request, Response, NextFunction } from 'express';
import cors from 'cors';
import dotenv from 'dotenv';
dotenv.config();

import bcrypt from 'bcrypt';
import jwt from 'jsonwebtoken';
import sqlite3, { Database as SqliteDatabase } from 'sqlite3';

const app = express();

const PORT = 3000;

// Allowed downloadable artifacts (name -> filename)
const DOWNLOADABLES: Record<string, string> = {
  benchmark: 'benchmark.zip',
  hiddendataset: 'HiddenDataset.zip',
  extendedhiddendataset: 'HiddenDataset_extended.zip',
};

/**
 * SQL DB FORMAT
 * CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE,
            password_hash TEXT
  )
 * CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            display_name TEXT,
            short_name TEXT,
            version TEXT,
            full_name TEXT,
            pub_title TEXT,
            pub_authors TEXT,
            pub_venue TEXT,
            pub_url TEXT,
            description TEXT,
            hardware TEXT,
            parameters TEXT,
            availability TEXT,
            availability_url TEXT,
            contact_email TEXT,
            status TEXT CHECK(status IN ('uncompleted', 'published')),
            FOREIGN KEY(user_id) REFERENCES users(id),
            UNIQUE(short_name, version)
  )
 */
app.use(cors());
app.use(express.json());
// app.use(bodyParser.json());

app.use(helmet()); // Set secure HTTP headers
app.use(hpp()); // Prevent HTTP Parameter Pollution

// Basic rate limiter to limit repeated requests to public APIs
const limiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 100, // Limit each IP to 100 requests per windowMs
});
app.use(limiter);

app.listen(PORT, () => {
  console.log(`Benchmark server running on http://localhost:${PORT}`);
});

const sqliteVerbose = sqlite3.verbose();
const db: SqliteDatabase = new sqliteVerbose.Database('./data.db');

const SECRET = process.env.JWT_SECRET;
if (!SECRET) {
  throw new Error('JWT_SECRET is not defined in environment');
}

interface AuthenticatedRequest extends Request {
  user?: any;
  file?: Express.Multer.File;
}

// Auth middleware
function authenticateToken(req: AuthenticatedRequest, res: Response, next: NextFunction): void {
  const token = req.headers['authorization']?.split(' ')[1];
  if (!token) {
    res.sendStatus(401);
    console.error('API access: No token provided');
    return;
  }
  if (!SECRET) {
    res.sendStatus(500);
    console.error('API access: No JWT secret configured');
    return;
  }
  jwt.verify(token, SECRET as string, (err: any, user: any) => {
    if (err) {
      res.sendStatus(403);
      console.error('API access: Provided token is invalid: ', err);
      return;
    }
    req.user = user;
    next();
  });
}

// Register user
app.post(
  '/api/register',
  body('email').isEmail().normalizeEmail(),
  body('password').isLength({ min: 6 }).trim().escape(),
  (req: Request, res: Response, next: NextFunction) => {
    (async () => {
      console.log('Incoming register:', req.body.email);
      const errors = validationResult(req);
      if (!errors.isEmpty()) {
        console.error('Validation errors:', errors.array());
        return res.status(400).json({ errors: errors.array() });
      }

      const { email, password } = req.body;
      const hash = await bcrypt.hash(password, 10);
      db.run('INSERT INTO users (email, password_hash) VALUES (?, ?)', [email, hash], (err: Error | null) => {
        if (err) {
          console.error('SQLite error (register):', err);
          return res.status(400).json({ error: 'User already exists' });
        }
        res.json({ message: 'Registered' });
      });
    })().catch(next);
  }
);

// Login
app.post(
  '/api/login',
  body('email').isEmail().normalizeEmail(),
  body('password').isString().trim().escape(),
  (req: Request, res: Response, next: NextFunction) => {
    (async () => {
      // log incoming email
      console.log('Incoming login:', req.body.email);
      const errors = validationResult(req);
      if (!errors.isEmpty()) {
        return res.status(400).json({ errors: errors.array() });
      }

      const { email, password } = req.body;
      db.get('SELECT * FROM users WHERE email = ?', [email], async (err: Error | null, user: any) => {
        if (!user || !(await bcrypt.compare(password, user.password_hash))) {
          console.log('Invalid credentials for ', email);
          return res.status(401).json({ error: 'Invalid credentials' });
        }
        console.log('Login successful for ', user.email);
        const token = jwt.sign({ id: user.id, email: user.email }, SECRET, { expiresIn: '24h' });
        res.json({ token });
      });
    })().catch(next);
  }
);

// Get user's submissions
app.get('/api/submissions', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const userId = req.user?.id;

  db.all('SELECT * FROM submissions WHERE user_id = ?', [userId], (err: Error | null, rows: any[]) => {
    if (err) {
      console.error('SQLite error (get submissions):', err);
      return res.status(500).json({ error: 'Database error retrieving submissions.' });
    }
    res.json(rows);
  });

  
});

// Create submission
app.post('/api/submissions', authenticateToken, (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  (async () => {
    console.log('Incoming submission:', req.body);

    const {
      shortName,
      version,
      fullName,
      pubTitle,
      pubAuthors,
      pubVenue,
      pubUrl,
      description,
      hardware,
      parameters,
      availability,
      availabilityUrl,
      status,
      contactEmail
    } = req.body;

    if (status !== 'uncompleted' && status !== 'published') {
      return res.status(400).json({ error: 'Invalid status. Must be either "uncompleted" or "published"' });
    }

    const display_name = `${shortName}${version ? ' v' + version : ''}`;
    var submissionID: number;

    db.get(
      'SELECT id FROM submissions WHERE short_name = ? AND version = ?',
      [shortName, version],
      (err: Error | null, existing: any) => {
        if (err) {
          console.error('SQLite error (check existing):', err);
          return res.status(500).json({ error: 'Database error during uniqueness check' });
        }
        if (existing) {
          return res.status(400).json({ error: 'A submission with the same short name and version already exists' });
        }

        db.run(
          `INSERT INTO submissions 
            (user_id, display_name, short_name, version, full_name, pub_title, pub_authors, pub_venue, pub_url, description, hardware, parameters, availability, availability_url, contact_email, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          [req.user.id, display_name, shortName, version, fullName, pubTitle, pubAuthors, pubVenue, pubUrl, description, hardware, parameters, availability, availabilityUrl, contactEmail, status],
          function (err: Error | null) {
            if (err) {
              console.error('SQLite error (submission):', err);
              return res.status(500).json({ error: 'Failed to create submission' });
            }
            submissionID = this.lastID;
            console.log('Submission saved with ID:', submissionID);

            // Save file submission_info.json with req.body content
            const submissionInfo = {
              shortName,
              version,
              fullName,
              pubTitle,
              pubAuthors,
              pubVenue,
              pubUrl,
              description,
              hardware,
              parameters,
              availability,
              availabilityUrl,
              contactEmail
            };

            const submissionDir = `${__dirname}/../submissions/${submissionID}`;
            // You can use submissionDir here for further processing if needed
            fs.mkdirSync(submissionDir, { recursive: true });
            fs.writeFileSync(`${submissionDir}/submission_info.json`, JSON.stringify(submissionInfo, null, 2), 'utf-8');
            console.log('Saved submission_info.json for submission', submissionID);

            res.json({ message: 'Submission saved', id: submissionID });
          }
        );
      }
    );
  })().catch(next);
});


// Get submission by id for continuation
app.get('/api/submissions/:id/continue', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const submissionId = req.params.id;

  db.get('SELECT * FROM submissions WHERE id = ?', [submissionId], (err: Error | null, submission: any) => {
    if (err) {
      console.error('SQLite error (get submission by id):', err);
      return res.status(500).json({ error: 'Database error' });
    }

    if (!submission) {
      return res.status(404).json({ error: 'Submission not found' });
    }

    if (submission.status === 'uncompleted' && submission.user_id === req.user?.id) {
      return res.json(submission);
    }
    res.status(403).json({ error: 'Unauthorized access to submission' });
  });
});

// Get submission by id for submission details when published
app.get('/api/submissions/:id', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const submissionId = req.params.id;

  db.get('SELECT * FROM submissions WHERE id = ?', [submissionId], (err: Error | null, submission: any) => {
    if (err) {
      console.error('SQLite error (get submission by id):', err);
      return res.status(500).json({ error: 'Database error' });
    }

    if (!submission) {
      return res.status(404).json({ error: 'Submission not found' });
    }

    if (submission.status === 'published') {
      return res.json(submission);
    }
    res.status(403).json({ error: 'Unauthorized access to submission' });
  });
});

app.get('/api/submissions/:id/evaluation', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const submissionId = req.params.id;
  console.log("Loading detailed metrics for submission ", submissionId);
  db.get('SELECT * FROM submissions WHERE id = ?', [submissionId], (err: Error | null, submission: any) => {
    if (err) {
      console.error('SQLite error (get submission for evaluation):', err);
      return res.status(500).json({ error: 'Database error' });
    }

    if (!submission) {
      return res.status(404).json({ error: 'Submission not found' });
    }

    if (submission.status !== 'published') {
      return res.status(403).json({ error: 'Evaluation not available until submission is published' });
    }

    const evalPath = `${__dirname}/../submissions/${submissionId}/evaluation.json`;
    if (!fs.existsSync(evalPath)) {
      return res.status(404).json({ error: 'evaluation.json not found' });
    }

    try {
      const raw = fs.readFileSync(evalPath, 'utf-8');
      const data = JSON.parse(raw);
      return res.json(data);
    } catch (e) {
      console.error('Failed to read/parse evaluation.json:', e);
      return res.status(500).json({ error: 'Failed to read evaluation.json' });
    }
  });
});

// Get config.json for published submission
app.get('/api/submissions/:id/config', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const submissionId = req.params.id;
  db.get('SELECT * FROM submissions WHERE id = ?', [submissionId], (err: Error | null, submission: any) => {
    if (err) {
      console.error('SQLite error (get submission for config):', err);
      return res.status(500).json({ error: 'Database error' });
    }
    if (!submission) {
      return res.status(404).json({ error: 'Submission not found' });
    }
    if (submission.status !== 'published') {
      return res.status(403).json({ error: 'Config not available until submission is published' });
    }
    const configPath = `${__dirname}/../submissions/${submissionId}/config.json`;
    if (!fs.existsSync(configPath)) {
      return res.status(404).json({ error: 'config.json not found' });
    }
    try {
      const raw = fs.readFileSync(configPath, 'utf-8');
      try {
        const data = JSON.parse(raw);
        return res.json(data);
      } catch (parseErr) {
        console.error('Failed to parse config.json:', parseErr);
        return res.status(500).json({ error: 'Failed to parse config.json' });
      }
    } catch (e) {
      console.error('Failed to read config.json:', e);
      return res.status(500).json({ error: 'Failed to read config.json' });
    }
  });
});

app.delete('/api/submissions/:id', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const submissionId = req.params.id;

  db.get('SELECT * FROM submissions WHERE id = ?', [submissionId], (err: Error | null, submission: any) => {
    if (err) {
      console.error('SQLite error (fetch before delete):', err);
      return res.status(500).json({ error: 'Database error' });
    }

    if (!submission) {
      return res.status(404).json({ error: 'Submission not found' });
    }

    if (submission.user_id !== req.user?.id) {
      return res.status(403).json({ error: 'Unauthorized to delete this submission' });
    }

    // TODO: Maybe prohibit user to delete published submission. Currently removed to allow testing

    db.run('DELETE FROM submissions WHERE id = ?', [submissionId], (err: Error | null) => {
      if (err) {
        console.error('SQLite error (delete submission):', err);
        return res.status(500).json({ error: 'Failed to delete submission' });
      }

      res.json({ message: 'Submission deleted successfully' });
    });
  });
});

function saveResults(submissionId: string, uploadPath: string): Promise<void> {
  const evalPath = `${uploadPath}/evaluation.json`;

  // Helper to promisify db.run
  const run = (sql: string, params: any[] = []) => new Promise<void>((resolve, reject) => {
    db.run(sql, params, (err: Error | null) => (err ? reject(err) : resolve()));
  });

  return (async () => {
    // Mark submission as published
    await run('UPDATE submissions SET status = ? WHERE id = ?', ['published', submissionId]);

    // Read and parse
    if (!fs.existsSync(evalPath)) {
      console.warn(`evaluation.json not found for submission ${submissionId} at ${evalPath}`);
      return; // nothing else to save
    }
    const raw = fs.readFileSync(evalPath, 'utf-8');
    let rawdata: any;
    try {
      rawdata = JSON.parse(raw);
    } catch (e) {
      console.error('Failed to parse evaluation.json:', e);
      return; 
    }

    const overall = rawdata?.overall;
    if (!overall || typeof overall !== 'object') {
      console.warn('No overall section in evaluation.json for submission', submissionId);
      return;
    }

    const datasetNames = Object.keys(overall);
    if (!datasetNames.length) {
      console.warn('No datasets found in evaluation.json for submission', submissionId);
      return;
    }

    const insertScoreSql = `INSERT INTO scores (submission_id, dataset, angle, sip, joint_pos, jitter, abs_jitter, drift, foot_pen, foot_sliding, mpjve, trans_2m, trans_5m)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`;

    for (const datasetName of datasetNames) {
      const data = overall[datasetName];
      if (!data || typeof data !== 'object') {
        console.warn('Dataset', datasetName, 'missing in evaluation.json overall for submission', submissionId);
        continue;
      }

      const angle = data.angle ?? null;
      const sip = data.sip ?? null;
      const joint_pos = data.joint_pos ?? null;
      const jitter = data.jitter ?? null;
      const abs_jitter = data.abs_jitter ?? null;
      const drift = data.drift ?? null;
      const foot_pen = data.foot_pen ?? null;
      const foot_sliding = data.foot_sliding ?? null;
      const mpjve = data.mpjve ?? null;
      const trans_2m = data.trans_2m ?? null;
      const trans_5m = data.trans_5m ?? null;

      await run(insertScoreSql, [
        submissionId,
        datasetName,
        angle,
        sip,
        joint_pos,
        jitter,
        abs_jitter,
        drift,
        foot_pen,
        foot_sliding,
        mpjve,
        trans_2m,
        trans_5m,
      ]);
    }
  })();
}

// Download all submission files as a zip (excluding files in blacklist)
app.get('/api/submissions/:id/download', authenticateToken, (req: AuthenticatedRequest, res: Response) => {
  const submissionId = req.params.id;

  // Configurable blacklist of files to exclude from download
  const blacklist = ['eval.log'];

  db.get('SELECT * FROM submissions WHERE id = ?', [submissionId], (err: Error | null, submission: any) => {
    if (err) {
      console.error('SQLite error (get submission by id for download):', err);
      return res.status(500).json({ error: 'Database error' });
    }
    if (!submission) {
      return res.status(404).json({ error: 'Submission not found' });
    }
    if (submission.status !== 'published') {
      return res.status(403).json({ error: 'Submission is not published' });
    }

    const folderPath = __dirname + '/../submissions/' + submissionId;
    if (!fs.existsSync(folderPath)) {
      return res.status(404).json({ error: 'Submission files not found' });
    }
    let files: string[] = [];
    try {
      files = fs.readdirSync(folderPath).filter(f => !blacklist.includes(f));
    } catch (e) {
      console.error('Failed to read submission folder:', e);
      return res.status(500).json({ error: 'Failed to read submission files' });
    }
    if (files.length === 0) {
      return res.status(404).json({ error: 'No files to download for this submission' });
    }
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', `attachment; filename=submission-${submissionId}.zip`);
    const archive = archiver('zip', { zlib: { level: 7 } });
    archive.on('error', (err: Error) => {
      console.error('Archiver error:', err);
      res.status(500).end();
    });
    archive.pipe(res);
    for (const file of files) {
      const filePath = folderPath + '/' + file;
      archive.file(filePath, { name: file });
    }
    archive.finalize();
  });
});

// Upload and evaluate submission file
app.post('/api/submissions/:id/upload', authenticateToken, upload.array('files', 12), async (req: AuthenticatedRequest, res: Response) => {
  await (async () => {
    const submissionId = req.params.id;
    const files = (req.files as Express.Multer.File[]) || [];

    if (!files.length) {
      return res.status(400).json({ error: 'No files uploaded' });
    }

    // ensure .pt files only
    const invalidFiles = files.filter(f => !f.originalname.toLowerCase().endsWith('.pt'));
    if (invalidFiles.length > 0) {
      // Clean up uploaded temp files (optional, but good practice)
      for (const f of invalidFiles) {
        try { fs.unlinkSync(f.path); } catch (e) { console.warn(`Failed to remove invalid file ${f.path}`); }
      }
      return res.status(400).json({
        error: `Only .pt (PyTorch) files are allowed. Invalid files: ${invalidFiles.map(f => f.originalname).join(', ')}`
      });
    }

    const uploadPath = `${__dirname}/../submissions/${submissionId}`;
    // Remove previous evaluation.json and any .pt files if they exist from previous uploads
    const evalPath = `${uploadPath}/evaluation.json`;
    if (fs.existsSync(evalPath)) {
      fs.unlinkSync(evalPath);
    }
    if (fs.existsSync(uploadPath)) {
      const filesInUpload = fs.readdirSync(uploadPath);
      for (const file of filesInUpload) {
        if (file.endsWith('.pt')) {
          try {
            fs.unlinkSync(`${uploadPath}/${file}`);
          } catch (e) {
            console.error(`Failed to remove old .pt file: ${file}`, e);
          }
        }
      }
    }


    // Parse config from form data and save to config.json
    let config: any = {};
    if (req.body?.config) {
      try {
        config = JSON.parse(req.body.config);
      } catch (e) {
        console.error('Failed to parse config:', e);
        return res.status(400).json({ error: 'Invalid config JSON' });
      }
    }
    const configPath = `${uploadPath}/config.json`;
    try {
      fs.writeFileSync(configPath, JSON.stringify(config, null, 2), 'utf-8');
      console.log('Saved config.json for submission', submissionId);
    } catch (e) {
      console.error('Failed to save config.json:', e);
      return res.status(500).json({ error: 'Failed to save config.json' });
    }

    // Remove previous log if it exists
    const logPath = `${uploadPath}/eval.log`;
    if (fs.existsSync(logPath)) fs.unlinkSync(logPath);

    // Save each file using its incoming name (frontend enforces standardized names, e.g., totalcapture.pt)
    for (const f of files) {
      const target = `${uploadPath}/${f.originalname.toLowerCase()}`;
      fs.renameSync(f.path, target);
    }

    console.log("Starting evaluation for submission", submissionId);

    const BASE_PATH = '/Users/sebas/git/t-bt-2025-benchmarkingSparseInertialPoseEstimation-SebastianHubold';

    const docker = spawn('docker', [
      'run', '--rm',
      '-v', `${BASE_PATH}/src/platform/backend/submissions:/submissions`,
      '-v', `${BASE_PATH}/data/smplx_models:/workspace/data/smplx_models`,
      '-v', `${BASE_PATH}/src/experimental/pip:/workspace/src/experimental/pip`,
      '-v', `${BASE_PATH}/data/PIP:/workspace/data/PIP`,
      '-v', `${BASE_PATH}/data/processed:/workspace/data/processed`,
      'pip-env',
      'python', `/workspace/src/experimental/pip/evaluate.py`,
      'eval',
      '--path', `/submissions/${submissionId}`
    ]);

    const logStream = fs.createWriteStream(logPath, { flags: 'a' });
    docker.stdout.pipe(logStream);
    docker.stderr.pipe(logStream);

    docker.on('close', (code) => {
      const status = code === 0 ? 'evaluated' : 'error';
      console.log(`Evaluation completed for submission ${submissionId} with status: ${status}`);

      if (code === 0) {
        saveResults(submissionId, uploadPath)
          .then(() => {
            console.log(`Results saved for submission ${submissionId}.`);
            res.status(200).json({ message: 'Evaluation completed.', redirect: `/submission/${submissionId}` });
          })
          .catch((err: any) => {
            console.error('Failed to save results:', err);
            // Still respond success for the evaluation; frontend can reload submission page which may retry fetching scores
            res.status(200).json({ message: 'Evaluation completed (results save issue).', redirect: `/submission/${submissionId}` });
          });
      } else {
        res.status(500).json({ error: 'Evaluation failed.' });
      }
    });
  })();
});

// Public scoreboard
app.get('/api/scoreboard/:dataset', (req: Request, res: Response) => {
  const { dataset } = req.params;
  db.all(
    `SELECT s.display_name, sc.submission_id, sc.angle, sc.sip, sc.joint_pos, sc.jitter, sc.abs_jitter, sc.drift, sc.foot_pen, sc.foot_sliding, sc.mpjve, sc.trans_2m, sc.trans_5m
     FROM scores sc
     JOIN submissions s ON sc.submission_id = s.id
     WHERE sc.dataset = ?`, 
     [dataset],
    (err: Error | null, rows: any[]) => {
      if (err) {
        console.error('SQLite error (get scoreboard):', err);
        return res.status(500).json({ error: 'Database error retrieving scoreboard.' });
      }
      res.json(rows);
    }
  );
});


app.get('/api/download/:name', authenticateToken, (req: AuthenticatedRequest, res: Response): void => {
  // Clean and normalize input name
  const rawName = req.params.name;
  const name = String(rawName)
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9_-]/g, '');

  // Enforce allowlist
  const filename = DOWNLOADABLES[name];
  if (!filename) {
    res.status(404).json({ error: 'Unknown download target' });
    return;
  }

  const filePath = `${__dirname}/../downloadable/${filename}`;

  if (!fs.existsSync(filePath)) {
    console.error('Download file missing:', filePath);
    res.status(404).json({ error: 'File not found on server' });
    return;
  }

  res.setHeader('Content-Type', 'application/zip');
  res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);

  const stream = fs.createReadStream(filePath);
  stream.on('error', (err) => {
    console.error('Download stream error:', err);
    if (!res.headersSent) {
      res.status(500).end();
    }
  });

  stream.pipe(res);
});