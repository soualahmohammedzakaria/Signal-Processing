// Runs one experiment outside of the page, so that the page stays responsive.
import * as labs from "./labs.js";

self.onmessage = ({ data: { task, params } }) => {
  let last = 0;
  const onProgress = (value) => {
    if (value - last < 0.01 && value < 1) return;
    last = value;
    self.postMessage({ progress: value });
  };
  try {
    self.postMessage({ result: labs[task]({ ...params, onProgress }) });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
