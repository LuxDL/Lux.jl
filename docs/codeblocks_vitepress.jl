module CodeBlocksVitepress

using CRC32c: crc32c
using Documenter: Documenter
using DocumenterCodeBlocks: DocumenterCodeBlocks
using DocumenterVitepress: DocumenterVitepress

const MarkdownAST = Documenter.MarkdownAST

abstract type VitepressCodeBlocksStep <: Documenter.Builder.DocumentPipeline end

Documenter.Selectors.order(::Type{VitepressCodeBlocksStep}) = 5.9

function Documenter.Selectors.runner(
    ::Type{VitepressCodeBlocksStep}, doc::Documenter.Document
)
    any(f -> f isa DocumenterVitepress.MarkdownVitepress, doc.user.format) || return nothing
    haskey(doc.plugins, DocumenterCodeBlocks.CodeBlocks) || return nothing
    plugin = doc.plugins[DocumenterCodeBlocks.CodeBlocks]
    "julia" in plugin.languages || return nothing
    @info "CodeBlocksVitepress: transforming Julia code blocks for VitePress"
    vp_ctx = _build_vitepress_context(doc)
    edits = Function[]
    for page in values(doc.blueprint.pages)
        process_page!(page, doc, plugin, vp_ctx, edits)
    end
    for apply! in edits
        apply!()
    end
    return nothing
end

struct VitepressContext
    anchor_map::Dict{Tuple{Documenter.Page,String},String}
end

function _build_vitepress_context(doc::Documenter.Document)
    anchor_map = Dict{Tuple{Documenter.Page,String},String}()
    for (object, docsnode) in doc.internal.objects
        vp_anchor = DocumenterVitepress.sanitized_anchor_label(docsnode.anchor)
        slug = Documenter.slugify(object)
        get!(anchor_map, (docsnode.page, slug), vp_anchor)
        if hasfield(typeof(docsnode), :subslugs)
            for subslug in docsnode.subslugs
                get!(anchor_map, (docsnode.page, subslug), vp_anchor)
            end
        end
    end
    return VitepressContext(anchor_map)
end

function _build_rel_to_page(doc::Documenter.Document, from_page::Documenter.Page)
    from_html = DocumenterCodeBlocks._get_url(
        DocumenterCodeBlocks.page_key(doc, from_page), true
    )
    rel_to_page = Dict{String,Documenter.Page}()
    for p in values(doc.blueprint.pages)
        to_html = DocumenterCodeBlocks._get_url(DocumenterCodeBlocks.page_key(doc, p), true)
        doc_rel = DocumenterCodeBlocks._pretty_url(
            DocumenterCodeBlocks._relhref(from_html, to_html), true
        )
        rel_to_page[doc_rel] = p
    end
    return rel_to_page
end

function _vitepress_relurl(
    doc::Documenter.Document, from_page::Documenter.Page, to_page::Documenter.Page
)
    from_page === to_page && return ""
    from_key = replace(DocumenterCodeBlocks.page_key(doc, from_page), "\\" => "/")
    to_key = replace(DocumenterCodeBlocks.page_key(doc, to_page), "\\" => "/")
    from_key == to_key && return ""
    from_dir = dirname(from_key)
    base = isempty(from_dir) ? "." : from_dir
    if basename(to_key) == "index.md"
        to_dir = dirname(to_key)
        target = isempty(to_dir) ? "." : to_dir
        rel = replace(relpath(target, base), "\\" => "/")
        return rel == "." ? "./" : string(rel, "/")
    else
        to_clean = first(splitext(to_key))
        return replace(relpath(to_clean, base), "\\" => "/")
    end
end

function _rewrite_href(
    href::AbstractString,
    from_page::Documenter.Page,
    doc::Documenter.Document,
    rel_to_page::Dict{String,Documenter.Page},
    anchor_map::Dict{Tuple{Documenter.Page,String},String},
)
    idx = findfirst('#', href)
    idx === nothing && return String(href)
    doc_rel = SubString(href, firstindex(href), prevind(href, idx))
    frag = SubString(href, nextind(href, idx))
    to_page = get(rel_to_page, doc_rel, nothing)
    to_page === nothing && return String(href)
    vp_anchor = get(anchor_map, (to_page, String(frag)), String(frag))
    return string(_vitepress_relurl(doc, from_page, to_page), "#", vp_anchor)
end

function make_vitepress_resolver(
    plugin,
    doc,
    page,
    tips,
    self_ids,
    mod,
    vp_ctx::VitepressContext,
    rel_to_page::Dict{String,Documenter.Page},
)
    plugin.reference_links || return nothing
    cache = Dict{Tuple{String,Union{Int,DocumenterCodeBlocks.AtLeast,Nothing}},Any}()
    isself(href, ids) = any(id -> href == "#" * id, ids)
    return function (name, arity)
        r = get!(cache, (name, arity)) do
            raw = DocumenterCodeBlocks.resolve_reference(name, doc, page, arity, plugin, mod)
            raw === nothing && return nothing
            new_href = _rewrite_href(raw.href, page, doc, rel_to_page, vp_ctx.anchor_map)
            new_targets = map(raw.targets) do t
                thref = _rewrite_href(t.href, page, doc, rel_to_page, vp_ctx.anchor_map)
                ttipkey = if t.tipkey == t.href
                    thref
                elseif startswith(t.tipkey, t.href)
                    string(thref, SubString(t.tipkey, ncodeunits(t.href) + 1))
                else
                    _rewrite_href(t.tipkey, page, doc, rel_to_page, vp_ctx.anchor_map)
                end
                (href=thref, tipkey=ttipkey, label=t.label, sig=t.sig, brief=t.brief)
            end
            (href=new_href, targets=new_targets)
        end
        r === nothing && return nothing
        if self_ids !== nothing &&
            (isself(r.href, self_ids) || any(t -> isself(t.href, self_ids), r.targets))
            return nothing
        end
        if tips !== nothing
            for t in r.targets
                get!(tips, t.tipkey, t)
            end
        end
        return r
    end
end

mutable struct PageContext
    doc::Documenter.Document
    page::Documenter.Page
    plugin::DocumenterCodeBlocks.CodeBlocks
    vp_ctx::VitepressContext
    rel_to_page::Dict{String,Documenter.Page}
    seen::Dict{String,Int}
    tips::Dict{String,Any}
    counter::Int
    named::Dict{String,Int}
    edits::Vector{Function}
end

function process_page!(
    page::Documenter.Page,
    doc::Documenter.Document,
    plugin::DocumenterCodeBlocks.CodeBlocks,
    vp_ctx::VitepressContext,
    edits::Vector{Function},
)
    ctx = PageContext(
        doc,
        page,
        plugin,
        vp_ctx,
        _build_rel_to_page(doc, page),
        Dict{String,Int}(),
        Dict{String,Any}(),
        0,
        Dict{String,Int}(),
        edits,
    )
    transform_siblings!(collect(page.mdast.children), ctx)
    if plugin.popups && !isempty(ctx.tips)
        tips_str = replace(DocumenterCodeBlocks.tips_html(ctx.tips), "\n" => "&#10;")
        raw_node = MarkdownAST.Node(
            Documenter.RawNode(:html, string("<div v-pre>\n", tips_str, "\n</div>"))
        )
        push!(edits, () -> push!(page.mdast.children, raw_node))
    end
    return nothing
end

function _should_transform_codeblock(el::MarkdownAST.CodeBlock, in_code_group::Bool)
    in_code_group && return false
    info = strip(el.info)
    contains(info, '[') && return false
    return info == "julia" ||
           info == "julia-repl" ||
           info == "jldoctest" ||
           startswith(info, "julia ") ||
           startswith(info, "julia-repl ") ||
           startswith(info, "jldoctest ")
end

function _wrap_vitepress(
    lang_class::AbstractString, lang_label::AbstractString, pre_html::AbstractString
)
    clean_pre = replace(pre_html, "\n" => "&#10;")
    return string(
        "<div class=\"language-",
        lang_class,
        " dcb-code-block\" v-pre>",
        "<button title=\"Copy Code\" class=\"copy\"></button>",
        "<span class=\"lang\">",
        lang_label,
        "</span>",
        clean_pre,
        "</div>",
    )
end

function _defer_replace_node_html!(
    edits::Vector{Function}, node::MarkdownAST.Node, html::AbstractString
)
    push!(edits, () -> _replace_node_html!(node, html))
    return nothing
end

function _replace_node_html!(node::MarkdownAST.Node, html::AbstractString)
    MarkdownAST.insert_after!(node, MarkdownAST.Node(Documenter.RawNode(:html, html)))
    MarkdownAST.unlink!(node)
    return nothing
end

function _next_start(meta, ctx::PageContext, docstring::Bool)
    if meta === nothing || docstring
        return 1
    elseif meta.line_counter === :continue
        return ctx.counter + 1
    elseif meta.line_counter === :named && meta.name !== nothing
        return get(ctx.named, meta.name, 0) + 1
    else
        return 1
    end
end

function _advance_counter!(ctx::PageContext, meta, start::Int, nlines::Int, docstring::Bool)
    docstring && return nothing
    ctx.counter = start + nlines - 1
    if meta !== nothing && meta.name !== nothing
        ctx.named[meta.name] = start + nlines - 1
    end
    return nothing
end

function _render_codeblock(
    source::AbstractString,
    kind::Symbol,
    ctx::PageContext;
    docstring::Bool=false,
    self_ids=nothing,
    default_mod=nothing,
)
    meta = DocumenterCodeBlocks._consume_blockmeta!(
        ctx.plugin, ctx.doc, ctx.page, kind, source
    )
    mod = meta === nothing ? default_mod : meta.mod
    start = _next_start(meta, ctx, docstring)
    resolve = make_vitepress_resolver(
        ctx.plugin, ctx.doc, ctx.page, ctx.tips, self_ids, mod, ctx.vp_ctx, ctx.rel_to_page
    )
    id = DocumenterCodeBlocks.block_id(source, ctx.seen)

    if kind === :block
        jldoctest = crc32c(source) in ctx.plugin.jldoctests
        m = jldoctest ? match(DocumenterCodeBlocks._OUTPUT_RE, source) : nothing
        html = if m === nothing
            DocumenterCodeBlocks.highlight_julia_html(source; resolve)
        else
            input = SubString(source, firstindex(source), prevind(source, m.offset))
            output = SubString(source, m.offset)
            DocumenterCodeBlocks.highlight_julia_html(input; resolve) *
            DocumenterCodeBlocks._escape_html(output)
        end
        line_htmls = DocumenterCodeBlocks.split_highlighted(html)
        nlines = length(line_htmls)
        pre_html = if !ctx.plugin.line_numbers || nlines < ctx.plugin.min_lines
            DocumenterCodeBlocks.plain_pre(
                id, DocumenterCodeBlocks.CODE_CLASSES, join(line_htmls, "\n")
            )
        else
            DocumenterCodeBlocks.numbered_pre(
                id, DocumenterCodeBlocks.CODE_CLASSES, line_htmls, start
            )
        end
        _advance_counter!(ctx, meta, start, nlines, docstring)
        return _wrap_vitepress("julia", "julia", pre_html), nlines
    else
        html = DocumenterCodeBlocks.highlight_repl_html(source; resolve)
        line_htmls = DocumenterCodeBlocks.split_highlighted(html)
        nlines = length(line_htmls)
        pre_html =
            if ctx.plugin.line_numbers &&
                ctx.plugin.repl_line_numbers &&
                nlines >= ctx.plugin.min_lines
                DocumenterCodeBlocks.numbered_pre(
                    id, DocumenterCodeBlocks.CODE_CLASSES, line_htmls, start
                )
            else
                DocumenterCodeBlocks.plain_pre(id, DocumenterCodeBlocks.CODE_CLASSES, html)
            end
        _advance_counter!(ctx, meta, start, nlines, docstring)
        return _wrap_vitepress("julia-repl", "julia-repl", pre_html), nlines
    end
end

function _first_repl_source(node::MarkdownAST.Node)
    for child in node.children
        c = child.element
        if c isa MarkdownAST.CodeBlock && startswith(c.info, "julia-repl")
            return c.code
        end
    end
    return nothing
end

function _ansi_to_html(text::AbstractString)
    buf = IOBuffer()
    printer = Documenter.HTMLWriter.ANSIColoredPrinters.HTMLPrinter(
        IOBuffer(text); root_tag="span", root_class="ansi"
    )
    show(buf, MIME"text/html"(), printer)
    return String(take!(buf))
end

function _render_multicodeblock(
    node::MarkdownAST.Node,
    first_source::AbstractString,
    ctx::PageContext;
    docstring::Bool=false,
    self_ids=nothing,
    default_mod=nothing,
)
    meta = DocumenterCodeBlocks._consume_blockmeta!(
        ctx.plugin, ctx.doc, ctx.page, :multi, first_source
    )
    mod = meta === nothing ? default_mod : meta.mod
    start = _next_start(meta, ctx, docstring)
    resolve = make_vitepress_resolver(
        ctx.plugin, ctx.doc, ctx.page, ctx.tips, self_ids, mod, ctx.vp_ctx, ctx.rel_to_page
    )
    htmls = String[]
    sources = String[]
    for (i, child) in enumerate(node.children)
        c = child.element
        c isa MarkdownAST.CodeBlock || continue
        is_input = startswith(c.info, "julia-repl")
        if i > 1 && is_input
            push!(htmls, "")
            push!(sources, "")
        end
        push!(sources, c.code)
        if is_input
            push!(htmls, DocumenterCodeBlocks.highlight_repl_html(c.code; resolve))
        else
            push!(htmls, _ansi_to_html(c.code))
        end
    end
    id = DocumenterCodeBlocks.block_id(join(sources, "\n"), ctx.seen)
    html = join(htmls, "\n")
    line_htmls = DocumenterCodeBlocks.split_highlighted(html)
    nlines = length(line_htmls)
    pre_html =
        if ctx.plugin.line_numbers &&
            ctx.plugin.repl_line_numbers &&
            nlines >= ctx.plugin.min_lines
            DocumenterCodeBlocks.numbered_pre(
                id, DocumenterCodeBlocks.CODE_CLASSES, line_htmls, start
            )
        else
            DocumenterCodeBlocks.plain_pre(id, DocumenterCodeBlocks.CODE_CLASSES, html)
        end
    _advance_counter!(ctx, meta, start, nlines, docstring)
    return _wrap_vitepress("julia-repl", "julia-repl", pre_html)
end

function _transform_multioutput!(
    node::MarkdownAST.Node,
    ctx::PageContext;
    docstring::Bool=false,
    self_ids=nothing,
    default_mod=nothing,
)
    for child in collect(node.children)
        el = child.element
        if el isa MarkdownAST.CodeBlock
            kind = DocumenterCodeBlocks._block_kind(el)
            kind === nothing && continue
            if !_should_transform_codeblock(el, false)
                DocumenterCodeBlocks._consume_blockmeta!(
                    ctx.plugin, ctx.doc, ctx.page, kind, el.code
                )
                continue
            end
            wrapped, _ = _render_codeblock(
                el.code,
                kind,
                ctx;
                docstring=docstring,
                self_ids=self_ids,
                default_mod=default_mod,
            )
            push!(
                ctx.edits,
                () -> begin
                    MarkdownAST.insert_after!(
                        child,
                        MarkdownAST.Node(
                            Documenter.MultiOutputElement(
                                Documenter.RawNode(:html, wrapped)
                            ),
                        ),
                    )
                    MarkdownAST.unlink!(child)
                end,
            )
        elseif el isa Documenter.MultiOutputElement
            if el.element isa MarkdownAST.Node
                transform_siblings!(
                    collect(el.element.children),
                    ctx;
                    docstring=docstring,
                    self_ids=self_ids,
                    default_mod=default_mod,
                )
            end
        else
            transform_siblings!(
                collect(child.children),
                ctx;
                docstring=docstring,
                self_ids=self_ids,
                default_mod=default_mod,
            )
        end
    end
    return nothing
end

function _transform_docsnode!(docs::Documenter.DocsNode, ctx::PageContext)
    self_ids = Set{String}([DocumenterVitepress.sanitized_anchor_label(docs.anchor)])
    for (idx, docstringast) in enumerate(docs.mdasts)
        doc_meta = idx <= length(docs.metas) ? docs.metas[idx] : Dict{Symbol,Any}()
        doc_mod = get(doc_meta, :module, nothing)
        children = collect(docstringast.children)
        isempty(children) && continue
        start_idx = 1
        first_child = children[1]
        if first_child.element isa MarkdownAST.CodeBlock
            sig_code = first_child.element
            sig_kind = DocumenterCodeBlocks._block_kind(sig_code)
            meta = if sig_kind === nothing
                nothing
            else
                DocumenterCodeBlocks._consume_blockmeta!(
                    ctx.plugin, ctx.doc, ctx.page, sig_kind, sig_code.code
                )
            end
            mod = meta === nothing ? doc_mod : meta.mod
            resolve = make_vitepress_resolver(
                ctx.plugin,
                ctx.doc,
                ctx.page,
                ctx.tips,
                self_ids,
                mod,
                ctx.vp_ctx,
                ctx.rel_to_page,
            )
            highlighted = replace(
                DocumenterCodeBlocks.highlight_julia_html(
                    sig_code.code; resolve, binding=true
                ),
                "\n" => "&#10;",
            )
            sig_html = string(
                "<div class=\"dcb-signature\" v-pre><pre><code class=\"",
                DocumenterCodeBlocks.CODE_CLASSES,
                "\">",
                highlighted,
                "</code></pre></div>",
            )
            _defer_replace_node_html!(ctx.edits, first_child, sig_html)
            start_idx = 2
        end
        if start_idx <= length(children)
            transform_siblings!(
                @view(children[start_idx:end]),
                ctx;
                docstring=true,
                self_ids=self_ids,
                default_mod=doc_mod,
            )
        end
    end
    return nothing
end

function transform_siblings!(
    siblings, ctx::PageContext; docstring::Bool=false, self_ids=nothing, default_mod=nothing
)
    in_code_group = false
    for child in siblings
        el = child.element
        if el isa MarkdownAST.Paragraph
            txt = strip(Documenter.MDFlatten.mdflatten(child))
            if startswith(txt, ":::code-group") || startswith(txt, "::: code-group")
                in_code_group = true
            elseif in_code_group && txt == ":::"
                in_code_group = false
            end
        elseif el isa MarkdownAST.CodeBlock
            kind = DocumenterCodeBlocks._block_kind(el)
            if kind === nothing || !_should_transform_codeblock(el, in_code_group)
                kind !== nothing && DocumenterCodeBlocks._consume_blockmeta!(
                    ctx.plugin, ctx.doc, ctx.page, kind, el.code
                )
                continue
            end
            wrapped, _ = _render_codeblock(
                el.code,
                kind,
                ctx;
                docstring=docstring,
                self_ids=self_ids,
                default_mod=default_mod,
            )
            _defer_replace_node_html!(ctx.edits, child, wrapped)
        elseif el isa Documenter.MultiCodeBlock
            if el.language == "julia-repl"
                first_src = _first_repl_source(child)
                if first_src !== nothing
                    wrapped = _render_multicodeblock(
                        child,
                        first_src,
                        ctx;
                        docstring=docstring,
                        self_ids=self_ids,
                        default_mod=default_mod,
                    )
                    _defer_replace_node_html!(ctx.edits, child, wrapped)
                end
            end
        elseif el isa Documenter.MultiOutput
            _transform_multioutput!(
                child, ctx; docstring=docstring, self_ids=self_ids, default_mod=default_mod
            )
        elseif el isa Documenter.DocsNode
            _transform_docsnode!(el, ctx)
        elseif el isa Documenter.DocsNodes
            for docstr in el.docs
                if docstr isa MarkdownAST.Node && docstr.element isa Documenter.DocsNode
                    _transform_docsnode!(docstr.element, ctx)
                elseif docstr isa Documenter.DocsNode
                    _transform_docsnode!(docstr, ctx)
                end
            end
        elseif el isa Documenter.EvalNode
            el.result === nothing || transform_siblings!(
                collect(el.result.children),
                ctx;
                docstring=docstring,
                self_ids=self_ids,
                default_mod=default_mod,
            )
        else
            transform_siblings!(
                collect(child.children),
                ctx;
                docstring=docstring,
                self_ids=self_ids,
                default_mod=default_mod,
            )
        end
    end
    return nothing
end

end # module CodeBlocksVitepress
