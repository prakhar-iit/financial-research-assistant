import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

// Renders model answers as Markdown (GFM: tables, lists, bold, code).
// react-markdown builds React elements and ignores raw HTML, so model output
// can't inject markup into the page.
const components = {
  a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  table: ({ node, ...props }) => (
    <div className="table-wrap">
      <table {...props} />
    </div>
  ),
};

export default function Markdown({ children }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
      {children}
    </ReactMarkdown>
  );
}
