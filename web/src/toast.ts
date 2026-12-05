export const toast = (t: string) => window.dispatchEvent(new CustomEvent("sl-toast", { detail: t }));
