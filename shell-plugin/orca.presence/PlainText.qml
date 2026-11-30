import QtQuick
import qs.Commons
import qs.Commons as Commons

// Hardened plain-text element: guarantees Text.PlainText everywhere in
// orca.presence so untrusted transcript, reply, tool, or error text can
// never trigger Qt RichText/AutoText parsing or external resource loads.
Text {
  textFormat: Text.PlainText
  font.family: Style.font.family
  color: Commons.Color.foreground
}
