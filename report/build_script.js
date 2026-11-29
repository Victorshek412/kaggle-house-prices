// Builds report/Video_script.docx from the slides' speaker notes (report/slides/script_rows.json).
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType, AlignmentType } = require("docx");
const FONT = "Times New Roman";
// `--private` fills in the names from report/team.json (gitignored; the repository is public):
// members[0] is Member 1 (slides 8-14) and members[1] is Member 2 (slides 1-7).
const TEAM = process.argv.includes("--private") ? JSON.parse(fs.readFileSync(path.join(__dirname, "team.json"), "utf8")) : null;
const nameOf = { "Member 1": TEAM ? TEAM.members[0].name : "Member 1", "Member 2": TEAM ? TEAM.members[1].name : "Member 2" };
const fill = (text) => TEAM ? text.replace(/\[team name\]/gi, TEAM.team).replace(/\[(Member [12])\]/g, (_, m) => nameOf[m]) : text;
const rows = JSON.parse(fs.readFileSync(path.join(__dirname, "slides", "script_rows.json"), "utf8"))
  .map(([n, id, who, count, text]) => [n, id, who, count, fill(text)]);
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
const widths = [900, 1500, 6626];
const cell = (text, i, header) => new TableCell({
  borders, width: { size: widths[i], type: WidthType.DXA },
  shading: header ? { fill: "E7E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined,
  margins: { top: 60, bottom: 60, left: 100, right: 100 },
  children: [new Paragraph({ children: [new TextRun({ text, font: FONT, size: 24, bold: header })] })],
});
const span = (who) => { const n = rows.filter((r) => r[2] === who).map((r) => r[0]); return `${Math.min(...n)} to ${Math.max(...n)}`; };
const words = (who) => rows.filter((r) => r[2] === who).reduce((a, r) => a + r[3], 0);
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 24 } } } },
  sections: [{
    properties: { page: { margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 } } },
    children: [
      new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: "House Price Prediction: video script", font: FONT, size: 32, bold: true })] }),
      new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: `About ${Math.round((words("Member 1") + words("Member 2")) / 140 * 10) / 10} minutes at a normal speaking pace (140 words per minute); time one full run before recording. ${nameOf["Member 2"]}: slides ${span("Member 2")} (${words("Member 2")} words). ${nameOf["Member 1"]}: slides ${span("Member 1")} (${words("Member 1")} words).${TEAM ? "" : " Replace [Member 1], [Member 2] and [team name] before recording."}`, font: FONT, size: 24, italics: true })] }),
      new Table({
        width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
        rows: [new TableRow({ tableHeader: true, children: ["Slide", "Speaker", "Script"].map((t, i) => cell(t, i, true)) }),
          ...rows.map((r) => new TableRow({ cantSplit: true, children: [String(r[0]), nameOf[r[2]], r[4]].map((t, i) => cell(t, i, false)) }))],
      }),
    ],
  }],
});
const out = TEAM ? path.join(__dirname, "private", `${TEAM.team}_Video_script.docx`) : path.join(__dirname, "Video_script.docx");
fs.mkdirSync(path.dirname(out), { recursive: true });
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out); });
