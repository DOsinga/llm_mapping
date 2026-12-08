use std::{
    fs::OpenOptions,
    io::{Cursor, Read, Seek, SeekFrom, Write},
};

type Header<'a> = Cursor<&'a [u8]>;

fn u32_at(cursor: &mut Header<'_>) -> u32 {
    let mut bytes = [0; 4];
    cursor.read_exact(&mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

fn u64_at(cursor: &mut Header<'_>) -> u64 {
    let mut bytes = [0; 8];
    cursor.read_exact(&mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}

fn text_at<'a>(cursor: &mut Header<'a>) -> &'a [u8] {
    let length = u64_at(cursor);
    let start = cursor.position();
    cursor.set_position(start + length);
    &cursor.get_ref()[start as usize..(start + length) as usize]
}

fn skip_value(cursor: &mut Header<'_>, tag: u32, count: u64) {
    let size = match tag {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..count {
                text_at(cursor);
            }
            return;
        }
        9 => {
            assert_eq!(count, 1);
            let tag = u32_at(cursor);
            let count = u64_at(cursor);
            skip_value(cursor, tag, count);
            return;
        }
        _ => panic!("unknown GGUF type {tag}"),
    };
    cursor.set_position(cursor.position() + size * count);
}

fn position(cursor: &Header<'_>) -> usize {
    cursor.position() as usize
}

fn main() -> std::io::Result<()> {
    let path = std::env::args_os().nth(1).expect("pass a copy of the GGUF");
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let mut bytes = vec![0; 32 * 1024 * 1024];
    file.read_exact(&mut bytes)?;
    let mut cursor = Header::new(&bytes);
    assert_eq!(&bytes[..4], b"GGUF");
    cursor.set_position(4);
    assert_eq!(u32_at(&mut cursor), 3);
    let tensors = u64_at(&mut cursor);
    let fields = u64_at(&mut cursor);

    let mut norm_flag = None;
    for _ in 0..fields {
        let name = text_at(&mut cursor);
        let type_position = position(&cursor);
        let tag = u32_at(&mut cursor);
        if name == b"nemotron_h_moe.expert_weights_norm" {
            assert!(matches!(tag, 0 | 7) && bytes[position(&cursor)] <= 1);
            norm_flag = Some(type_position);
        }
        skip_value(&mut cursor, tag, 1);
    }
    let metadata_end = position(&cursor);
    let mut rewritten = Vec::new();
    let mut flattened = 0;
    for _ in 0..tensors {
        let start = position(&cursor);
        let name = std::str::from_utf8(text_at(&mut cursor)).unwrap();
        let dims_start = position(&cursor);
        let dims = u32_at(&mut cursor);
        let shape: Vec<_> = (0..dims).map(|_| u64_at(&mut cursor)).collect();
        let dims_end = position(&cursor);
        cursor.set_position(cursor.position() + 12);
        let end = position(&cursor);

        if name.ends_with(".ssm_a")
            || name.ends_with(".ssm_d")
            || name.ends_with(".ssm_norm.weight")
        {
            let &[inner, outer] = shape.as_slice() else {
                panic!("expected two dimensions for {name}");
            };
            assert!(matches!((inner, outer), (1, 64) | (512, 8)));
            rewritten.extend_from_slice(&bytes[start..dims_start]);
            rewritten.extend_from_slice(&1_u32.to_le_bytes());
            rewritten.extend_from_slice(&(inner * outer).to_le_bytes());
            rewritten.extend_from_slice(&bytes[dims_end..end]);
            flattened += 1;
        } else {
            rewritten.extend_from_slice(&bytes[start..end]);
        }
    }
    let header_end = position(&cursor);
    let mut header = bytes[..metadata_end].to_vec();
    let flag_offset = norm_flag.expect("no expert normalization flag");
    header[flag_offset..flag_offset + 4].copy_from_slice(&0_u32.to_le_bytes());
    header[16..24].copy_from_slice(&(fields + 1).to_le_bytes());

    let key = b"nemotron.compat.padding";
    let pad = 8 * flattened - (8 + key.len() + 4 + 8);
    header.extend_from_slice(&(key.len() as u64).to_le_bytes());
    header.extend_from_slice(key);
    header.extend_from_slice(&8_u32.to_le_bytes());
    header.extend_from_slice(&(pad as u64).to_le_bytes());
    header.resize(header.len() + pad, b' ');
    header.extend_from_slice(&rewritten);
    assert_eq!(header.len(), header_end);

    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header)?;
    println!("Normalized the expert flag and {flattened} tensor shapes in the GGUF header.");
    Ok(())
}
