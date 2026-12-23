//! # Date expert
//!
//! Gregorian-calendar date arithmetic via Julian Day Number. Dates are encoded
//! as `{year: int, month: 1..=12, day: 1..=31}` objects.
//!
//! ## Ops
//!
//! - `days_between {from: date, to: date} → int`
//! - `weeks_between {from: date, to: date} → int`
//! - `day_of_week {date: date} → int` (ISO-8601: 1 = Monday, 7 = Sunday)
//! - `add_days {date: date, days: int} → date`
//! - `is_leap_year {year: int} → bool`
//! - `days_in_month {year: int, month: 1..=12} → int`

use expert_interface::{arg_i64, arg_u64, expert_exports, json, Value};

expert_exports!(
    id = "date",
    tier = 2,
    description = "Date arithmetic: days between, day of week, date +/- N days, leap year",
    version = "0.2.0",
    ops = [
        ("days_between",  ["from", "to"]),
        ("weeks_between", ["from", "to"]),
        ("day_of_week",   ["date"]),
        ("add_days",      ["date", "days"]),
        ("is_leap_year",  ["year"]),
        ("days_in_month", ["year", "month"]),
    ],
    dispatch = dispatch
);

fn dispatch(op: &str, args: &Value) -> Option<Value> {
    match op {
        "days_between" => {
            let (ay, am, ad) = ymd(args, "from")?;
            let (by, bm, bd) = ymd(args, "to")?;
            Some(json!((to_jdn(by, bm, bd) - to_jdn(ay, am, ad)).abs()))
        }
        "weeks_between" => {
            let (ay, am, ad) = ymd(args, "from")?;
            let (by, bm, bd) = ymd(args, "to")?;
            Some(json!((to_jdn(by, bm, bd) - to_jdn(ay, am, ad)).abs() / 7))
        }
        "day_of_week" => {
            let (y, m, d) = ymd(args, "date")?;
            Some(json!(day_of_week_index(to_jdn(y, m, d))))
        }
        "add_days" => {
            let (y, m, d) = ymd(args, "date")?;
            let delta = arg_i64(args, "days")?;
            let jdn = to_jdn(y, m, d).checked_add(delta)?;
            if !(to_jdn(0, 1, 1)..=to_jdn(MAX_YEAR as i32, 12, 31)).contains(&jdn) { return None; }
            let (ny, nm, nd) = from_jdn(jdn);
            Some(json!({"year": ny, "month": nm, "day": nd}))
        }
        "is_leap_year" => Some(json!(is_leap(year(arg_i64(args, "year")?)?))),
        "days_in_month" => {
            let y = year(arg_i64(args, "year")?)?;
            let m = u32::try_from(arg_u64(args, "month")?).ok()?;
            if !(1..=12).contains(&m) { return None; }
            Some(json!(days_in_month(y, m)))
        }
        _ => None,
    }
}

/// Extract `{year, month, day}` object into an (i32, u32, u32) triple.
fn ymd(args: &Value, key: &str) -> Option<(i32, u32, u32)> {
    let obj = args.get(key)?;
    let y = year(obj.get("year")?.as_i64()?)?;
    let m = u32::try_from(obj.get("month")?.as_u64()?).ok()?;
    let d = u32::try_from(obj.get("day")?.as_u64()?).ok()?;
    if d == 0 || d > days_in_month(y, m) { return None; }
    Some((y, m, d))
}

/// Years the day-number arithmetic is exact for. It divides towards zero, so
/// it is wrong before 4800 BC, and `from_jdn` counts years in an `i32`.
const MAX_YEAR: i64 = 1_000_000;

fn year(y: i64) -> Option<i32> {
    (0..=MAX_YEAR).contains(&y).then_some(y as i32)
}

fn to_jdn(y: i32, m: u32, d: u32) -> i64 {
    let a = (14 - m as i32) / 12;
    let y4 = y + 4800 - a;
    let m4 = m as i32 + 12 * a - 3;
    d as i64 + (153 * m4 as i64 + 2) / 5 + 365 * y4 as i64
        + y4 as i64 / 4 - y4 as i64 / 100 + y4 as i64 / 400 - 32045
}

fn from_jdn(jdn: i64) -> (i32, u32, u32) {
    let a = jdn + 32044;
    let b = (4 * a + 3) / 146097;
    let c = a - (146097 * b) / 4;
    let d = (4 * c + 3) / 1461;
    let e = c - (1461 * d) / 4;
    let m = (5 * e + 2) / 153;
    let day = (e - (153 * m + 2) / 5 + 1) as u32;
    let month = (m + 3 - 12 * (m / 10)) as u32;
    let year = (100 * b + d - 4800 + m / 10) as i32;
    (year, month, day)
}

/// ISO-8601 day-of-week: 1 = Monday, 7 = Sunday.
fn day_of_week_index(jdn: i64) -> i64 {
    jdn.rem_euclid(7) + 1
}

fn is_leap(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap(y) { 29 } else { 28 },
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_date_that_does_not_exist_is_declined() {
        let feb = |day: u32| json!({"date": {"year": 2023, "month": 2, "day": day}});
        assert_eq!(dispatch("day_of_week", &feb(28)), Some(json!(2)));
        for args in [
            feb(29),
            json!({"date": {"year": 2023, "month": 4_294_967_298u64, "day": 1}}),
            json!({"date": {"year": 4_294_969_319i64, "month": 1, "day": 1}}),
        ] {
            assert_eq!(dispatch("day_of_week", &args), None, "{args}");
        }
        assert_eq!(dispatch("days_in_month", &json!({"year": 2023, "month": 13})), None);
    }

    #[test]
    fn adding_days_out_of_range_is_declined() {
        let add = |days: i64| {
            dispatch("add_days", &json!({"date": {"year": 2024, "month": 2, "day": 28}, "days": days}))
        };
        assert_eq!(add(2), Some(json!({"year": 2024, "month": 3, "day": 1})));
        for days in [i64::MAX, 1 << 40, -(1 << 40)] {
            assert_eq!(add(days), None, "{days}");
        }
    }
}
