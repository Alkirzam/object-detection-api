/**
 * main.js — VisionCore Global JavaScript
 * Module: 7147COMP Enterprise Machine Learning
 * Description: Shared client-side behaviour used across all pages.
 *              Page-specific logic lives in each template's page_scripts block.
 */

"use strict";

/* ─────────────────────────────────────────────────────────────────────────
   Auto-dismiss flash messages after 5 seconds
   ───────────────────────────────────────────────────────────────────────── */

(function initFlashAutoDismiss() {
    /**
     * Removes a flash notification element from the DOM with a fade-out.
     * @param {HTMLElement} flashEl - The flash element to dismiss.
     */
    function dismissFlash(flashEl) {
        flashEl.style.transition = "opacity 0.4s ease, transform 0.4s ease";
        flashEl.style.opacity    = "0";
        flashEl.style.transform  = "translateY(-6px)";
        setTimeout(() => {
            if (flashEl.parentElement) {
                flashEl.parentElement.removeChild(flashEl);
            }
        }, 400);
    }

    // Schedule dismissal for all present flash messages
    const flashes = document.querySelectorAll(".flash");
    flashes.forEach(function (flash) {
        setTimeout(() => dismissFlash(flash), 5000);
    });
})();

/* ─────────────────────────────────────────────────────────────────────────
   Confidence bar animation on results page
   Animate bar fills from 0 → target width after page load.
   ───────────────────────────────────────────────────────────────────────── */

(function animateConfidenceBars() {
    // Bars are rendered with a target width inline-style set by Jinja.
    // We animate from 0 to that target using a brief CSS transition.
    const fills = document.querySelectorAll(".conf-bar-fill");
    if (!fills.length) return;

    // Store target widths, reset to 0, then re-apply after layout paint.
    const targets = Array.from(fills).map(el => el.style.width);
    fills.forEach(el => { el.style.width = "0"; });

    requestAnimationFrame(function () {
        requestAnimationFrame(function () {
            fills.forEach(function (el, i) {
                el.style.width = targets[i];
            });
        });
    });
})();

/* ─────────────────────────────────────────────────────────────────────────
   Histogram bar animation on metrics page
   ───────────────────────────────────────────────────────────────────────── */

(function animateHistogramBars() {
    const histoFills = document.querySelectorAll(".histo-fill");
    if (!histoFills.length) return;

    const targets = Array.from(histoFills).map(el => el.style.width);
    histoFills.forEach(el => { el.style.width = "0"; });

    requestAnimationFrame(function () {
        requestAnimationFrame(function () {
            histoFills.forEach(function (el, i) {
                // Stagger each bar's animation for a cascade effect
                setTimeout(() => {
                    el.style.width = targets[i];
                }, i * 60);
            });
        });
    });
})();

/* ─────────────────────────────────────────────────────────────────────────
   Navigation: mark active link based on current path (fallback)
   The active class is also set by Jinja; this JS handles dynamic cases.
   ───────────────────────────────────────────────────────────────────────── */

(function setActiveNavLink() {
    const currentPath = window.location.pathname;
    const navLinks    = document.querySelectorAll(".nav__link");

    navLinks.forEach(function (link) {
        const linkPath = new URL(link.href, window.location.origin).pathname;
        if (linkPath === currentPath) {
            link.classList.add("nav__link--active");
        }
    });
})();
