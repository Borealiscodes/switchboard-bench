#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

pub const Q16_ONE: i32 = 65_536;

/// Dual-rail bit-plane block holding 64 complex ternary cells:
/// each lane encodes {-1, 0, +1} via disjoint (pos, neg) bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitPlane64 {
    pub r_pos: u64,
    pub r_neg: u64,
    pub i_pos: u64,
    pub i_neg: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleError {
    InvalidDualRail(u64),
}

impl BitPlane64 {
    pub const fn new(r_pos: u64, r_neg: u64, i_pos: u64, i_neg: u64) -> Self {
        Self {
            r_pos,
            r_neg,
            i_pos,
            i_neg,
        }
    }

    /// Non-zero bits mark lanes where both +1 and -1 rails are asserted.
    pub const fn fault_mask(self) -> u64 {
        (self.r_pos & self.r_neg) | (self.i_pos & self.i_neg)
    }

    pub const fn is_valid(self) -> bool {
        self.fault_mask() == 0
    }

    pub const fn validate(self) -> Result<Self, OracleError> {
        let mask = self.fault_mask();
        if mask == 0 {
            Ok(self)
        } else {
            Err(OracleError::InvalidDualRail(mask))
        }
    }
}

/// Real component of Hermitian-free complex dot product sum_k Re(a_k * b_k)
/// computed purely via bitwise masks and population counts.
pub fn contract_real_popcnt(a: BitPlane64, b: BitPlane64) -> Result<i32, OracleError> {
    a.validate()?;
    b.validate()?;

    let rr_pos = ((a.r_pos & b.r_pos).count_ones() + (a.r_neg & b.r_neg).count_ones()) as i32;
    let rr_neg = ((a.r_pos & b.r_neg).count_ones() + (a.r_neg & b.r_pos).count_ones()) as i32;
    let ii_pos = ((a.i_pos & b.i_pos).count_ones() + (a.i_neg & b.i_neg).count_ones()) as i32;
    let ii_neg = ((a.i_pos & b.i_neg).count_ones() + (a.i_neg & b.i_pos).count_ones()) as i32;

    // Re((ar + i*ai)(br + i*bi)) = ar*br - ai*bi
    Ok((rr_pos - rr_neg) - (ii_pos - ii_neg))
}

/// Saturating signed Q16.16 multiplication (never wraps on overflow).
pub const fn saturating_mul_q16(a: i32, b: i32) -> i32 {
    let prod = (a as i64) * (b as i64);
    let shifted = prod >> 16;
    if shifted > (i32::MAX as i64) {
        i32::MAX
    } else if shifted < (i32::MIN as i64) {
        i32::MIN
    } else {
        shifted as i32
    }
}

/// Standard IEEE 802.3 CRC32 (tableless bitwise loop for Phase 2 framing).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let mut i = 0;
    while i < bytes.len() {
        crc ^= bytes[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            bit += 1;
        }
        i += 1;
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_lane(bit: u32, re: i8, im: i8, p: &mut BitPlane64) {
        let m = 1u64 << bit;
        if re > 0 {
            p.r_pos |= m;
        } else if re < 0 {
            p.r_neg |= m;
        }
        if im > 0 {
            p.i_pos |= m;
        } else if im < 0 {
            p.i_neg |= m;
        }
    }

    #[test]
    fn traps_dual_rail_faults_across_1000_seeds() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..1000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let lane = (seed >> 58) as u32;
            let bit = 1u64 << lane;
            let bad_real = BitPlane64::new(bit, bit, 0, 0);
            let bad_imag = BitPlane64::new(0, 0, bit, bit);
            assert_eq!(bad_real.validate(), Err(OracleError::InvalidDualRail(bit)));
            assert_eq!(bad_imag.validate(), Err(OracleError::InvalidDualRail(bit)));
        }
    }

    #[test]
    fn contraction_matches_schoolbook_on_64_seeds() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let vals: [i8; 3] = [-1, 0, 1];
        for _ in 0..64 {
            let mut a = BitPlane64::new(0, 0, 0, 0);
            let mut b = BitPlane64::new(0, 0, 0, 0);
            let mut expected: i32 = 0;
            for lane in 0..64u32 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let ar = vals[((seed >> 10) % 3) as usize];
                let ai = vals[((seed >> 14) % 3) as usize];
                let br = vals[((seed >> 18) % 3) as usize];
                let bi = vals[((seed >> 22) % 3) as usize];
                pack_lane(lane, ar, ai, &mut a);
                pack_lane(lane, br, bi, &mut b);
                expected += (ar as i32) * (br as i32) - (ai as i32) * (bi as i32);
            }
            assert_eq!(contract_real_popcnt(a, b), Ok(expected));
        }
    }

    #[test]
    fn saturating_q16_bounds() {
        assert_eq!(saturating_mul_q16(Q16_ONE, Q16_ONE), Q16_ONE);
        assert_eq!(saturating_mul_q16(i32::MAX, Q16_ONE * 4), i32::MAX);
        assert_eq!(saturating_mul_q16(i32::MIN, Q16_ONE * 4), i32::MIN);
        assert_eq!(saturating_mul_q16(0, i32::MAX), 0);
    }

    #[test]
    fn crc32_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }
}
