globalThis.FalsifyAnalysis = (() => {
  const words = text => (text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}_]+/gu) || []);
  const months = 'January February March April May June July August September October November December'.split(' ');
  const dates = new Intl.DateTimeFormat('en-IN', {dateStyle:'medium', timeZone:'UTC'});
  const dayMs = 86400000;
  function day(text) {
    const match = text.match(/\b(\d{1,2}) ([A-Za-z]+) (\d{4})\b/u);
    if (!match) return null;
    const month = months.indexOf(match[2]);
    const date = new Date(Date.UTC(+match[3], month, +match[1]));
    return month >= 0 && date.getUTCMonth() === month && date.getUTCDate() === +match[1] ? +date : null;
  }
  const trigrams = tokens => new Set(tokens.slice(2).map((word,i) => [tokens[i], tokens[i+1],word].join(' ')));
  function analyze(rows) {
    const unique = [...new Map(rows.map(row => [row.id,row])).values()];
    const groups = [], byWord = new Map(), byDay = new Map();
    let eligible = 0;
    for (const row of unique) {
      if (row.day !== null) {
        if (!byDay.has(row.day)) byDay.set(row.day, []);
        byDay.get(row.day).push(row);
      }
      const tokens = words(row.text);
      if (tokens.length < 6) continue;
      eligible++;
      const grams = trigrams(tokens);
      const overlap = new Map();
      for (const gram of grams) {
        for (const id of byWord.get(gram) || []) overlap.set(id, (overlap.get(id) || 0) + 1);
      }
      const match = [...overlap.keys()].sort((a,b) => a-b).find(id => {
        const shared = overlap.get(id);
        return shared / (grams.size + groups[id].grams.size - shared) >= .65;
      });
      if (match !== undefined) groups[match].rows.push(row);
      else {
        const id = groups.length;
        groups.push({grams,rows:[row]});
        for (const gram of grams) {
          if (!byWord.has(gram)) byWord.set(gram,[]);
          byWord.get(gram).push(id);
        }
      }
    }
    let peak = null;
    for (const start of [...byDay.keys()].sort((a,b)=>a-b)) {
      const end = start + dayMs;
      const reviews = [...byDay.get(start), ...(byDay.get(end) || [])];
      if (!peak || reviews.length > peak.reviews.length) peak = {start,end,reviews};
    }
    const matches = groups.filter(g=>g.rows.length>1).map(g=>g.rows);
    return {unique:unique.length, eligible, matches, repeated:matches.reduce((sum,g)=>sum+g.length,0), peak,
      dated:[...byDay.values()].reduce((sum,g)=>sum+g.length,0)};
  }
  return {analyze,day,formatDay:value=>dates.format(value)};
})();
