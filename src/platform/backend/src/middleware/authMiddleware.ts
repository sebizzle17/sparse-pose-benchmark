import jwt, { JwtPayload } from 'jsonwebtoken';
import { Request, Response, NextFunction } from 'express';

// Extend Express Request to include user property
export interface AuthenticatedRequest extends Request {
  user?: JwtPayload | string;
}

export function verifyToken(req: AuthenticatedRequest, res: Response, next: NextFunction): Response | void {
  const authHeader = req.headers.authorization;
  const token = authHeader?.split(' ')[1];
  if (!token) {
    return res.status(401).json({ error: 'No token provided' });
  }
  try {
    const decoded = jwt.verify(token, process.env.JWT_SECRET as string);
    // Type guard: decoded can be string or JwtPayload
    req.user = decoded;
    next();
  } catch (err) {
    return res.status(403).json({ error: 'Invalid token' });
  }
}