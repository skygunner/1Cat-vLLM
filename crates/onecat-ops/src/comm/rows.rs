// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use anyhow::ensure;
use onecat_sys::DeviceBuffer;

/// Makes the calling rank ready for `rows_to_owners` and its companions, together with all other
/// ranks. `false` where the group has no full-mesh NVLink between 2 or 4 ranks.
pub fn rows_prepare(comm: &Comm) -> Result<bool> {
    let status = unsafe { ffi::onecat_comm_rows_prepare(comm.raw()) };
    if status == OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(status)?;
    Ok(true)
}

/// Rows of a buffer that the ranks exchange. Every rank names the same ones.
#[derive(Clone, Copy)]
pub struct RowExchange<'a> {
    /// Which of the exchanges that are under way at a time.
    pub slot: usize,
    pub buf: &'a DeviceBuffer,
    /// Where the rows begin, in bytes.
    pub offset: usize,
    pub num_rows: i32,
    pub row_bytes: usize,
}

impl RowExchange<'_> {
    fn check(&self) -> Result<()> {
        let bytes = self.num_rows.max(0) as usize * self.row_bytes;
        ensure!(
            self.offset + bytes <= self.buf.len(),
            "{} rows of {} bytes do not fit the buffer",
            self.num_rows,
            self.row_bytes
        );
        Ok(())
    }
}

/// Copy engines take the partial sums of `rows` to the ranks that own them, `ceil(num_rows / ranks)`
/// rows each. The peers' partial sums of the own rows arrive `stage_offset` bytes into `stage`, in
/// rank order. Queued behind the work on `stream`, which goes on meanwhile.
pub fn rows_to_owners(
    comm: &Comm,
    rows: &RowExchange<'_>,
    stage: &DeviceBuffer,
    stage_offset: usize,
    stream: OnecatStream,
) -> Result<()> {
    rows.check()?;
    let ranks = comm.world_size().max(1) as usize;
    let share = (rows.num_rows.max(0) as usize).div_ceil(ranks);
    ensure!(
        stage_offset + (ranks - 1) * share * rows.row_bytes <= stage.len(),
        "rows_to_owners: {} rows of {} bytes do not fit the staging buffer",
        rows.num_rows,
        rows.row_bytes
    );
    check(unsafe {
        ffi::onecat_comm_rows_to_owners(
            comm.raw(),
            rows.slot as i32,
            rows.buf.as_ptr(),
            rows.offset,
            stage.as_mut_ptr(),
            stage_offset,
            rows.num_rows,
            rows.row_bytes,
            stream,
        )
    })?;
    Ok(())
}

/// Copy engines take the own ones of `rows` to the same place in all peers' buffers.
pub fn rows_to_all(comm: &Comm, rows: &RowExchange<'_>, stream: OnecatStream) -> Result<()> {
    rows.check()?;
    check(unsafe {
        ffi::onecat_comm_rows_to_all(
            comm.raw(),
            rows.slot as i32,
            rows.buf.as_mut_ptr(),
            rows.offset,
            rows.num_rows,
            rows.row_bytes,
            stream,
        )
    })?;
    Ok(())
}

/// Holds `stream` until the rows last sent in `slot` are in, and the own ones on their way are read.
#[inline]
pub fn rows_wait(comm: &Comm, slot: usize, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_rows_wait(comm.raw(), slot as i32, stream) })?;
    Ok(())
}

/// `prefill_sandwich_norm_fp16` for the own rows only, with the peers' partial sums in `stage`
/// where `rows_to_owners` brought them.
#[inline]
pub fn sandwich_norm_own_rows_fp16(
    comm: &Comm,
    desc: &OnecatCommSandwichNormDesc,
    stage: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_sandwich_norm_own_rows_fp16(comm.raw(), desc, stage.as_ptr(), stream)
    })?;
    Ok(())
}
