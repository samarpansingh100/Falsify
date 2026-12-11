chrome.action.onClicked.addListener(async ({id}) => {
  if (id === undefined) return;
  try { await chrome.tabs.sendMessage(id, 'falsify-open'); }
  catch { /* The current tab has no supported content script. */ }
});
