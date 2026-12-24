import Foundation

/// Turns a day from the engine ("2026-07-23") into what people call it. The
/// engine decides which day it is and how long ago that was; this only words it.
enum DayName {
    static func text(isoDate: String, daysAgo: UInt32, locale: Locale = .current) -> String {
        switch daysAgo {
        case 0: return "Today"
        case 1: return "Yesterday"
        default: break
        }
        // A calendar date, not an instant: parsed and printed in the same zone so
        // that no offset can move it to the day before.
        let zone = TimeZone(secondsFromGMT: 0)
        let parser = DateFormatter()
        parser.locale = Locale(identifier: "en_US_POSIX")
        parser.timeZone = zone
        parser.dateFormat = "yyyy-MM-dd"
        guard let date = parser.date(from: isoDate) else { return isoDate }

        let formatter = DateFormatter()
        formatter.locale = locale
        formatter.timeZone = zone
        // Within a year, the weekday and date name one day only.
        formatter.setLocalizedDateFormatFromTemplate(daysAgo < 365 ? "EEEEMMMMd" : "EEEEMMMMdy")
        return formatter.string(from: date)
    }
}
