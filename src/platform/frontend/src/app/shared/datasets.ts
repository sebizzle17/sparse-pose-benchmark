export interface DatasetDef {
  name: string;
  label: string;
  filename: string;
}
// Defines the upload buttons in /upload
export const DATASETS: DatasetDef[] = [
  { name: 'totalcapture', label: 'TotalCapture (test)', filename: 'totalcapture.pt' },
  { name: 'uip_db',       label: 'UIP-DB (test)',       filename: 'uip_db.pt' },
  // { name: 'nymeria',      label: 'Nymeria',      filename: 'nymeria.pt' },
  // { name: 'dip_imu',      label: 'DIP-IMU',      filename: 'dip_imu.pt' },
  { name: 'amass',        label: 'AMASS (DanceDB)',        filename: 'amass.pt' },
  { name: 'gip_person1',  label: 'GIP-DB Person 1 (test)',          filename: 'gip_person1.pt' },
  { name: 'gip_person2',  label: 'GIP-DB Person 2 (test)',          filename: 'gip_person2.pt' },
  // { name: 'gip',          label: 'GIP (combined)',    filename: 'x.pt' },
  { name: 'hidden',       label: 'Hidden Dataset (test)', filename: 'hidden.pt' },
];

// mapping from name to label
export const DATASET_REALNAME: Record<string, string> = Object.fromEntries(
  DATASETS.map(d => [d.name, d.label])
);