# Falsify for Amazon India

Load the extension directory as an unpacked extension in Chrome. Open chrome://extensions, enable Developer mode, and use Load unpacked. Open an Amazon India product page on www.amazon.in and scroll to its reviews. Use the widget to open the report. The extension toolbar button can reopen a dismissed widget or open the report directly.

The report counts loaded review cards, groups shared wording and shows the busiest observed two-day window. Click a wording group or date window for excerpts and links back to the loaded review. Review text stays in the tab. The manifest includes no background collection or remote inference. The report displays descriptive observations without credibility scores or warnings.

This first build uses native JavaScript and Shadow DOM without a build step. Selectors follow Amazon review card patterns. Dates currently require the English day-month-year format. The sample covers loaded cards and may reflect the site's filters and sorting. The browser fixture verifies the interaction against representative markup. Live Amazon India layout compatibility still needs a manual check.
