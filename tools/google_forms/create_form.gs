/**
 * Builds the annotation Google Form for one dataset from forms_<dataset>.csv,
 * which `python -m taxorec make-human-eval` writes next to the sheets.
 *
 * 1. Google Sheets: File > Import > Upload forms_<dataset>.csv ("Replace spreadsheet").
 *    Rename the sheet tab to the dataset name (it becomes the form title).
 * 2. Extensions > Apps Script, paste this file, save, run createForm().
 * 3. The log (View > Logs) prints the link to send and the edit link.
 *
 * Question titles start with the item id (R001, I001, ...); that is how
 * `python -m taxorec import-forms` maps the response export back to items,
 * so do not edit the titles.
 *
 * The study used a bilingual (Vietnamese and English) version of this form; it is
 * in commit 86b3047.
 */
function createForm() {
  var sheet = SpreadsheetApp.getActiveSheet();
  var rows = sheet.getDataRange().getDisplayValues();
  var header = rows.shift();
  var col = {};
  header.forEach(function (h, i) { col[h] = i; });
  ['task', 'item_id', 'section_title', 'title', 'help', 'choices'].forEach(function (name) {
    if (!(name in col)) throw new Error('missing column: ' + name);
  });

  var form = FormApp.create('Taxonomy annotation - ' + sheet.getName());
  form.setDescription(
    'A research-group study; participation is voluntary and unpaid. Work alone, without discussing ' +
    'the items with anyone; about 20-30 minutes. Open the link in a private window (Ctrl+Shift+N), ' +
    'signed out of Google, and not on a device or browser another annotator uses.');
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(true);
  // every respondent sees the questions of each section in a different order
  // (no order effects, and answers cannot be copied position by position)
  form.setShuffleQuestions(true);

  // declining ends the form at once; `import-forms` drops such rows
  var consent = form.addMultipleChoiceItem();
  consent.setTitle('Consent')
    .setHelpText('I have read the information sheet.')
    .setChoices([
      consent.createChoice('I agree to take part', FormApp.PageNavigationType.CONTINUE),
      consent.createChoice('I do not agree', FormApp.PageNavigationType.SUBMIT)])
    .setRequired(true);
  form.addPageBreakItem().setTitle('Annotator ID');
  var idItem = form.addTextItem()
    .setTitle('Annotator ID')
    .setHelpText('Use the code you were given, not your name')
    .setRequired(true);
  // one capital letter and two digits (e.g. A01); narrow it to the codes handed out
  idItem.setValidation(FormApp.createTextValidation()
    .setHelpText('One capital letter and two digits, e.g. A01')
    .requireTextMatchesPattern('^[A-Z][0-9]{2}$')
    .build());

  var lastTask = null;
  rows.forEach(function (r) {
    var task = r[col.task];
    if (task !== lastTask) {
      form.addPageBreakItem().setTitle(r[col.section_title]);
      lastTask = task;
    }
    var item = form.addMultipleChoiceItem()
      .setTitle(r[col.title])
      .setChoiceValues(String(r[col.choices]).split('|'))
      .setRequired(true);
    if (r[col.help]) item.setHelpText(r[col.help]);
  });

  Logger.log('Send this link: ' + form.getPublishedUrl());
  Logger.log('Edit link (keep private): ' + form.getEditUrl());
}
