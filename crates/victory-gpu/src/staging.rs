use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

const ARENA: u64 = 16 << 20;
const ARENA_PIECE_MOST: u64 = 4 << 20;

pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) data: *mut u8,
    pub(crate) arena: Option<usize>,
}

struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
    waiting: u32,
    sent_in: u64,
}

pub(crate) struct Staging {
    arenas: Vec<Arena>,
    current: Option<usize>,
    name: &'static str,
    made: fn(bool, u64),
}

// SAFETY: arenas are written only under the owner's lock; D3D12 resources are free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging {
            arenas: Vec::new(),
            current: None,
            name,
            made,
        }
    }

    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want {
            len,
            own,
            name,
            made,
        };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if self.current.is_none_or(|i| self.arenas[i].used + piece > ARENA) {
            let finished = crate::host::finished_count();
            let current = self.current;
            let free = self
                .arenas
                .iter()
                .enumerate()
                .position(|(i, a)| Some(i) != current && a.waiting == 0 && a.sent_in <= finished);
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].used = 0;
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece {
                buffer: made.buffer,
                offset: 0,
                data: made.data,
                arena: None,
            });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        self.arenas.push(Arena {
            buffer: made.buffer,
            data: made.data,
            used: 0,
            waiting: 0,
            sent_in: 0,
        });
        let piece = len.max(1).next_multiple_of(16);
        if self.current.is_none_or(|i| self.arenas[i].used + piece > ARENA) {
            self.current = Some(self.arenas.len() - 1);
        }
        Ok(self.cut_current(piece))
    }

    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = &mut self.arenas[i];
        let at = a.used;
        a.used += piece;
        a.waiting += 1;
        // SAFETY: `at + piece <= ARENA`, inside the arena's mapped upload buffer.
        Piece {
            buffer: a.buffer.clone(),
            offset: at,
            data: unsafe { a.data.add(at as usize) },
            arena: Some(i),
        }
    }

    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let a = &mut self.arenas[i];
            a.waiting = a.waiting.saturating_sub(1);
            a.sent_in = a.sent_in.max(number);
        }
    }
}

pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let (buffer, data) = host.upload_buffer(bytes)?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made {
            buffer,
            data,
            own: self.own,
            len: bytes,
        })
    }
}

pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}
