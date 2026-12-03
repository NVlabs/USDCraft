// USDCraft v2 project page: play clips only while visible, nav highlight, BibTeX copy.
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var clips = Array.prototype.slice.call(document.querySelectorAll('video[data-ambient]'));

  // Opening film (v1 style): silent, pausable, plays only while visible. The page title fades in when the
  // visitor starts scrolling (the film carries its own notebook title, so no timer reveal).
  var opening = document.querySelector('.opening');
  var film = document.querySelector('.opening-video');
  var toggle = document.querySelector('.opening-toggle');
  if (opening && film) {
    var reveal = function () { opening.classList.add('title-visible'); };
    window.addEventListener('scroll', function () { if (window.scrollY > 40) reveal(); }, { passive: true });
    if (window.scrollY > 40) reveal();
    opening.addEventListener('focusin', reveal);
    var userPaused = reduce, visible = true;
    var sync = function () {
      if (visible && !document.hidden && !userPaused) { var p = film.play(); if (p) p.catch(function () {}); }
      else film.pause();
      if (toggle) {
        toggle.textContent = film.paused ? '▶' : 'Ⅱ';
        toggle.setAttribute('aria-label', film.paused ? 'Play opening animation' : 'Pause opening animation');
      }
    };
    if (reduce) reveal();
    if (toggle) toggle.addEventListener('click', function () { userPaused = !film.paused; sync(); });
    film.addEventListener('play', sync); film.addEventListener('pause', function () { if (toggle) { toggle.textContent = '▶'; } });
    if ('IntersectionObserver' in window) new IntersectionObserver(function (e) { visible = e[0].isIntersecting; sync(); }, { threshold: 0.15 }).observe(film);
    document.addEventListener('visibilitychange', sync);
    sync();
  }

  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var v = e.target;
        if (e.isIntersecting && !reduce && !document.hidden) { var p = v.play(); if (p) p.catch(function () {}); }
        else v.pause();
      });
    }, { threshold: 0.25 });
    clips.forEach(function (v) { io.observe(v); });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) clips.forEach(function (v) { v.pause(); });
    });
  }

  var links = Array.prototype.slice.call(document.querySelectorAll('.nav-links a'));
  var sections = links.map(function (a) { return document.querySelector(a.getAttribute('href')); });
  function onScroll() {
    var y = window.scrollY + 120, idx = -1;
    sections.forEach(function (s, i) { if (s && s.offsetTop <= y) idx = i; });
    links.forEach(function (a, i) { a.classList.toggle('active', i === idx); });
  }
  window.addEventListener('scroll', onScroll, { passive: true }); onScroll();

  // Everyday Actions: filter the tiles by part type (a tile lists its types in data-types).
  var filters = Array.prototype.slice.call(document.querySelectorAll('.type-filter button'));
  var tiles = Array.prototype.slice.call(document.querySelectorAll('#action-grid .tile'));
  filters.forEach(function (b) {
    b.addEventListener('click', function () {
      var f = b.getAttribute('data-filter');
      filters.forEach(function (x) { x.classList.toggle('active', x === b); });
      tiles.forEach(function (t) {
        var show = f === 'all' || (' ' + t.getAttribute('data-types') + ' ').indexOf(' ' + f + ' ') >= 0;
        t.classList.toggle('hidden', !show);
      });
    });
  });

  var btn = document.querySelector('.bibtex-copy');
  if (btn) btn.addEventListener('click', function () {
    var text = document.querySelector('.bibtex code').textContent;
    navigator.clipboard.writeText(text).then(function () {
      btn.textContent = 'Copied'; setTimeout(function () { btn.textContent = 'Copy'; }, 1500);
    });
  });
})();
