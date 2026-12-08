use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::Cell;

pub(super) struct Progress {
    path: PathBuf,
    file: File,
}

impl Progress {
    pub(super) fn open(
        output: &Path,
        identity: &Value,
        total: usize,
    ) -> Result<(Self, Vec<Option<Cell>>)> {
        let path = output.with_extension("progress.jsonl");
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        file.try_lock()
            .with_context(|| format!("locking {}", path.display()))?;
        let mut cells: Vec<_> = (0..total).map(|_| None).collect();
        if file.metadata()?.len() == 0 {
            serde_json::to_writer(&mut file, identity)?;
            file.write_all(b"\n")?;
        } else {
            let mut reader = BufReader::new(&mut file);
            let mut line = Vec::new();
            let mut valid_length = reader.read_until(b'\n', &mut line)? as u64;
            ensure!(
                line.ends_with(b"\n") && serde_json::from_slice::<Value>(&line)? == *identity,
                "{} belongs to a different run; use a different output filename",
                path.display()
            );
            loop {
                line.clear();
                let bytes = reader.read_until(b'\n', &mut line)?;
                if !line.ends_with(b"\n") {
                    break;
                }
                let (index, cell): (usize, Cell) = serde_json::from_slice(&line)?;
                let slot = cells
                    .get_mut(index)
                    .context("progress contains a cell outside the grid")?;
                ensure!(slot.is_none(), "progress contains a duplicate cell");
                *slot = Some(cell);
                valid_length += bytes as u64;
            }
            file.set_len(valid_length)?;
            file.seek(SeekFrom::End(0))?;
        }
        Ok((Self { path, file }, cells))
    }

    pub(super) fn record(&mut self, index: u32, cell: &Cell) -> Result<()> {
        let mut line = serde_json::to_vec(&(index, cell))?;
        line.push(b'\n');
        self.file.write_all(&line)?;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<()> {
        fs::remove_file(&self.path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resumes_complete_cells_and_recovers_an_interrupted_write() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("world.png");
        let identity = json!({"model": "test", "width": 4});
        let (mut progress, _) = Progress::open(&output, &identity, 4)?;
        assert!(Progress::open(&output, &identity, 4).is_err());
        progress.record(2, &Cell::from_surface(0.2, 0.8, ("Land".into(), 0.8))?)?;
        progress.file.write_all(b"[3,")?;
        drop(progress);

        assert!(Progress::open(&output, &json!({"model": "other"}), 4).is_err());
        let (mut progress, cells) = Progress::open(&output, &identity, 4)?;
        assert!(cells[0].is_none() && cells[3].is_none());
        assert_eq!(cells[2].as_ref().unwrap().surface.land_share, 0.8);
        progress.record(3, &Cell::from_surface(0.9, 0.1, ("Water".into(), 0.9))?)?;
        drop(progress);
        let (progress, cells) = Progress::open(&output, &identity, 4)?;
        assert!(cells[2].is_some() && cells[3].is_some());
        progress.finish()?;
        assert!(!output.with_extension("progress.jsonl").exists());
        Ok(())
    }
}
