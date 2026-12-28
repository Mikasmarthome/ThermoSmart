// Runtime checks of the bundled card in Node with a minimal DOM stand-in (NOT a real browser).
// usage: node card_checks.js <repo-root>      exit code 0 = all passed, output = one line per check
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');
const root = process.argv[2] || '.';
const cardPath = path.join(root, 'custom_components/thermosmart/www/thermosmart-card.js');
const src = fs.readFileSync(cardPath, 'utf8');
let failed = 0;
const ok = (name, cond, extra) => { if (!cond) failed++; console.log((cond ? 'PASS ' : 'FAIL ') + name + (cond ? '' : '  ' + (extra || ''))); };

// ── minimal DOM stand-in ──────────────────────────────────────────────────
function stub() {                                         // an element that accepts any call
  const f = function () { return stub(); };
  return new Proxy(f, { get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === 'length' ? 0 :
    k === 'getBoundingClientRect' ? () => ({ left: 0, top: 0, width: 100, height: 100 }) :
    k === 'style' ? {} : k === 'dataset' ? {} : k === 'classList' ? { add() {}, remove() {}, toggle() {} } :
    (k === 'then') ? undefined : stub(), set: () => true, apply: () => stub() });
}
class FakeShadow { constructor() { this.innerHTML = ''; } querySelector() { return stub(); } querySelectorAll() { return []; } addEventListener() {} }
class HTMLElement { attachShadow() { this.shadowRoot = new FakeShadow(); return this.shadowRoot; } addEventListener() {} dispatchEvent() {} }
const registry = new Map();
const sandbox = { console, setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {}, Date, Math, JSON, Object, Array, String, Number, Promise, Error, Map, Set, parseFloat, isNaN,
  encodeURIComponent, HTMLElement, window: { customCards: [], addEventListener() {}, removeEventListener() {} }, document: { createElement: () => new HTMLElement(), addEventListener() {}, removeEventListener() {} },
  customElements: { get: n => registry.get(n), define: (n, c) => registry.set(n, c) }, ResizeObserver: class { observe() {} disconnect() {} } };
sandbox.window.window = sandbox.window;
// 1. syntax
try { new vm.Script(src, { filename: 'thermosmart-card.js' }); ok('javascript syntax', true); } catch (e) { ok('javascript syntax', false, e.message); }
// 2. custom element initialisation
try { vm.runInNewContext(src, sandbox, { filename: 'thermosmart-card.js' }); ok('script executes', true); } catch (e) { ok('script executes', false, e.stack); process.exit(1); }
const Card = registry.get('thermosmart-card');
ok('custom element thermosmart-card defined', typeof Card === 'function');
ok('custom element thermosmart-card-editor defined', typeof registry.get('thermosmart-card-editor') === 'function');
ok('registered once in customCards', sandbox.window.customCards.filter(c => c.type === 'thermosmart-card').length === 1);
const I18N = vm.runInNewContext(src + '\n;I18N', Object.assign({}, sandbox, { customElements: { get: () => undefined, define() {} }, window: { customCards: [] } }));
const tr = vm.runInNewContext(src + '\n;tr', Object.assign({}, sandbox, { customElements: { get: () => undefined, define() {} }, window: { customCards: [] } }));

function make(attrs, { state = 'heat', states = {}, lang = 'en', entity = 'climate.thermosmart_wohnzimmer' } = {}) {
  const c = new Card(); const hass = { language: lang, states: { [entity]: { state, attributes: { friendly_name: 'ThermoSmart – Wohnzimmer', current_temperature: 20.1, temperature: 21, min_temp: 15, max_temp: 30, ...attrs } }, ...states } };
  c.setConfig({ entity, disable_chart: true }); c.hass = hass; return c;
}
const key = (attrs, o) => make(attrs, o)._getData().stateKey;
const html = (attrs, o) => make(attrs, o).shadowRoot.innerHTML;

// 3. activity states
ok('reported heating -> heating', key({ hvac_action: 'heating' }) === 'heating');
ok('reported idle -> idle', key({ hvac_action: 'idle' }) === 'idle');
ok('reported off -> off', key({ hvac_action: 'off' }) === 'off');
ok('missing hvac_action, no demand info -> unknown (not off)', key({}) === 'unknown');
for (const v of [null, 'unknown', 'unavailable', '', 'cooling']) ok(`hvac_action ${JSON.stringify(v)} -> unknown`, key({ hvac_action: v }) === 'unknown');
ok('demand active without confirmed heating -> demand', key({ heating_activity: { requested_demand: { active: true } } }) === 'demand');
ok('demand inactive without report -> idle', key({ heating_activity: { requested_demand: { active: false } } }) === 'idle');
for (const act of [null, 'unknown', 'unavailable', 5, {}, { requested_demand: null }, { requested_demand: {} }]) ok(`heating_activity ${JSON.stringify(act)} -> unknown`, key({ heating_activity: act }) === 'unknown');
ok('demand never shown as heating', key({ heating_activity: { requested_demand: { active: true } } }) !== 'heating');
ok('reported heating wins over demand false', key({ hvac_action: 'heating', heating_activity: { requested_demand: { active: false } } }) === 'heating');
ok('reported idle wins over demand true', key({ hvac_action: 'idle', heating_activity: { requested_demand: { active: true } } }) === 'idle');
ok('hvac state off with no report -> off', key({}, { state: 'off' }) === 'off');
ok('observation mode wins', key({ observation_mode: true, hvac_action: 'heating' }) === 'obs');
// rendered label
const label = (attrs, lang) => { const d = make(attrs, { lang })._getData(); return { d, h: html(attrs, { lang }) }; };
for (const lang of ['en', 'de']) {
  const L = I18N[lang];
  ok(`rendered label heating (${lang})`, html({ hvac_action: 'heating' }, { lang }).includes(`>${L.heating}<`));
  ok(`rendered label demand (${lang})`, html({ heating_activity: { requested_demand: { active: true } } }, { lang }).includes(`>${L.demand}<`));
  ok(`rendered label unknown (${lang})`, html({}, { lang }).includes(`>${L.unknown}<`));
  ok(`rendered label off differs from unknown (${lang})`, L.off !== L.unknown && L.demand !== L.heating);
}
ok('card renders the zone name without the prefix', html({ hvac_action: 'idle' }).includes('Wohnzimmer') && !html({ hvac_action: 'idle' }).includes('ThermoSmart –'));
ok('target and current temperature in the output', make({}, {})._getData().currentTemp === 20.1 && make({})._getData().targetTemp === 21);
// 4. existing climate attributes
const d = make({ hvac_action: 'heating', learning_confidence: 62, preheat_time: 14, outdoor_temperature: 4.5, trv_setpoint: 23.5, summer_mode: false, window_open: false, heating_failure: false, preset_mode: 'comfort' })._getData();
ok('existing attributes read', d.confidence === 62 && d.preheat === 14 && d.outdoorTemp === 4.5 && d.trvSetpoint === 23.5 && d.preset === 'comfort' && d.summerMode === false);
ok('window open label wins over state', (() => { const c = make({ hvac_action: 'heating', window_open: true }, { lang: 'en' }); return c._statusLabel(c._getData()) === I18N.en.window_open; })());
ok('heating failure label wins', (() => { const c = make({ hvac_action: 'heating', heating_failure: true }, { lang: 'en' }); return c._statusLabel(c._getData()) === I18N.en.heating_failure; })());
// learning progress: the same label at every percentage, in every language
for (const lang of Object.keys(I18N)) {
  const wrong = [0, 49, 50, 62, 79, 80, 100].filter(p => {
    const h = html({ hvac_action: 'idle', learning_confidence: `${p}.0%` }, { lang });
    return !h.includes(`<span class="conf-lbl">${I18N[lang].learning_status}</span>`) || !h.includes(`<span class="conf-pct">${p}%</span>`);
  });
  ok(`learning label is fixed at every percentage (${lang})`, !!I18N[lang].learning_status && wrong.length === 0, wrong.join(','));
}
ok('former learning level texts are gone', Object.values(I18N).every(l => !('confident' in l) && !('learning' in l) && !('collecting' in l)));
// 5. learning / active switches
const sw = (l, a) => ({ 'switch.thermosmart_wohnzimmer_learning': { state: l, attributes: {} }, 'switch.thermosmart_wohnzimmer_active_control': { state: a, attributes: {} } });
let c = make({ hvac_action: 'idle' }, { states: sw('on', 'off') }); let dd = c._getData();
ok('learning switch on / active control off read from the switches', dd.learnOn === true && dd.activeOn === false, JSON.stringify([dd.learnOn, dd.activeOn]));
c = make({ hvac_action: 'idle' }, { states: sw('off', 'on') }); dd = c._getData();
ok('learning switch off / active control on', dd.learnOn === false && dd.activeOn === true);
c = make({ hvac_action: 'idle' }, { states: sw('unavailable', 'unavailable') }); dd = c._getData();
ok('unavailable switches are not "on"', dd.learnOn === false && dd.activeOn === false);
c = make({ hvac_action: 'idle', observation_mode: false }); dd = c._getData();
ok('no switch entities: follows observation_mode', dd.learnOn === true && dd.activeOn === true);
c = make({ hvac_action: 'idle', observation_mode: true }); dd = c._getData();
ok('no switch entities, observation mode', dd.learnOn === false && dd.activeOn === false);
// 6. missing entity / unavailable
ok('missing entity renders a not-found message', (() => { const k = new Card(); k.setConfig({ entity: 'climate.nope', disable_chart: true }); k.hass = { language: 'en', states: {} }; return k.shadowRoot.innerHTML.includes(I18N.en.not_found); })());
ok('entity state unavailable does not throw', (() => { try { make({}, { state: 'unavailable' }); return true; } catch (e) { return false; } })());
ok('setConfig without entity throws', (() => { try { new Card().setConfig({}); return false; } catch (e) { return true; } })());
// 7. documentation URLs and versions
const urls = [...src.matchAll(/https:\/\/github\.com\/Mikasmarthome\/[A-Za-z0-9_.-]+/g)].map(m => m[0]);
ok('documentation URLs point to the integration repository only', urls.length >= 2 && urls.every(u => u === 'https://github.com/Mikasmarthome/ThermoSmart'), urls.join(','));
const ver = (src.match(/const CARD_VERSION = '([^']+)'/) || [])[1];
const constPy = fs.readFileSync(path.join(root, 'custom_components/thermosmart/const.py'), 'utf8');
const asset = (constPy.match(/CARD_ASSET_VERSION\s*=\s*"([^"]+)"/) || [])[1];
ok('card version equals CARD_ASSET_VERSION', ver && ver === asset, `${ver} vs ${asset}`);
ok('card header version equals CARD_VERSION', src.includes(`ThermoSmart Lovelace Card v${ver}`));
// 8. translations and fallback
const langs = Object.keys(I18N); const base = Object.keys(I18N.en);
ok('24 languages', langs.length === 24, String(langs.length));
for (const k of ['heating', 'idle', 'off', 'demand', 'unknown']) ok(`key ${k} in every language`, langs.every(l => typeof I18N[l][k] === 'string' && I18N[l][k].length > 0), langs.filter(l => !I18N[l][k]).join(','));
const missing = langs.map(l => [l, base.filter(k => !(k in I18N[l]))]).filter(([, m]) => m.length);
ok('no language lacks a key of English (or falls back to German)', missing.length === 0, JSON.stringify(missing.slice(0, 3)));
ok('unknown language falls back to German', tr({ language: 'xx' }, 'heating') === I18N.de.heating);
ok('regional language code uses the base language', tr({ language: 'de-AT' }, 'heating') === I18N.de.heating && tr({ language: 'fr-CA' }, 'idle') === I18N.fr.idle);
ok('missing hass language falls back to German', tr(null, 'idle') === I18N.de.idle);
ok('unknown key returns the key', tr({ language: 'en' }, 'no_such_key') === 'no_such_key');
ok('different labels for heating, demand, unknown in every language', langs.every(l => new Set([I18N[l].heating, I18N[l].demand, I18N[l].unknown]).size === 3), langs.filter(l => new Set([I18N[l].heating, I18N[l].demand, I18N[l].unknown]).size !== 3).join(','));
console.log(failed ? `${failed} FAILED` : 'ALL PASSED'); process.exit(failed ? 1 : 0);
