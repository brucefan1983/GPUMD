#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import subprocess
from collections import Counter
from html import escape
from docutils import nodes
from sphinx import addnodes
from pybtex.database import parse_file
from pygments.lexer import RegexLexer
from pygments.token import Comment, Name, Number, Text
from sphinx.environment.adapters.toctree import TocTree
from sphinx.transforms import SphinxTransform

project = 'GPUMD'
author = 'The GPUMD developer team'
copyright = '2023'
site_url = 'https://gpumd.org'

version = ''
if len(version) == 0:
    process = subprocess.Popen(['git', 'tag'], stdout=subprocess.PIPE)
    stdout, _ = process.communicate()
    versions = [s for s in stdout.decode().split('\n') if len(s)]
    if len(versions) > 0:
        version = versions[-1]
    else:
        version = 'unknown'

extensions = [
    'sphinx_sitemap',
    'sphinx.ext.mathjax',
    'sphinxcontrib.bibtex',
    'sphinx_tabs.tabs']
bibtex_bibfiles = ['publications.bib']

templates_path = ['_templates']
source_suffix = '.rst'
master_doc = 'index'
pygments_style = 'sphinx'

html_logo = "_static/logo.png"
html_favicon = "_static/logo.ico"
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_context = {
    'current_version': version,
    'versions':
        [('latest release',
          '{}'.format(site_url)),
         ('development version',
          '{}/dev'.format(site_url))]}
htmlhelp_basename = 'GPUMDdoc'

# Options for LaTeX output
_PREAMBLE = r"""
\setcounter{tocdepth}{2}
\addto\captionsenglish{\renewcommand{\contentsname}{Contents}}
\hypersetup{allcolors=blue}
\usepackage{amsmath,amssymb}
\renewcommand{\vec}[1]{\boldsymbol{#1}}
\DeclareMathOperator*{\argmin}{\arg\!\min}
"""

latex_logo = html_logo
latex_elements = {
    'preamble': _PREAMBLE,
    'maketitle': r"""
\makeatletter
\hypersetup{pageanchor=false,pdftitle={\@title},pdfauthor={\@author}}
\begin{titlepage}
\centering\sffamily
\ifdefined\IfFontExistsTF\IfFontExistsTF{Lato}{\fontspec{Lato}}{}\fi
\definecolor{navy}{HTML}{183550}
\definecolor{slate}{HTML}{405B73}
\color{navy}
\vspace*{0.01\paperheight}
\includegraphics[width=0.30\paperwidth]{logo.png}\par
\vspace{0.03\paperheight}
{\fontsize{56}{64}\selectfont\bfseries GPUMD\par}
{\color{slate}\LARGE Graphics Processing Units Molecular Dynamics\par}
\vspace{0.035\paperheight}
{\color{slate}\rule{0.10\paperwidth}{0.7pt}\par}
\vspace{0.03\paperheight}
{\fontsize{28}{34}\selectfont\bfseries User Manual\par}
{\color{slate}\Large \version\par}
\vfill
{\Large\bfseries \@author\par}
{\color{slate}\large \@date\par}
\vspace*{0.035\paperheight}
\end{titlepage}
\cleardoublepage
\hypersetup{pageanchor=true}
\makeatother
""",
}
latex_documents = [
    (master_doc, 'GPUMD.tex', 'GPUMD User Manual',
     'The GPUMD Developer Team', 'manual', True),
]


# Options for manual page output
man_pages = [
    (master_doc, 'GPUMD', 'GPUMD documentation', [author], 1)
]


# Options for Texinfo output
texinfo_documents = [
    (master_doc, 'GPUMD', 'GPUMD documentation',
     author, 'GPUMD documentation', 'GPUMD', 'Miscellaneous'),
]


html_css_files = [
    'custom.css',
]


def add_publication_counts(app, doctree):
    if app.env.docname != 'publications':
        return
    bibfile = os.path.join(app.srcdir, 'publications.bib')
    app.env.note_dependency(bibfile)
    counts = Counter(entry.fields.get('year') for entry in parse_file(bibfile).entries.values())
    for title in doctree.findall(nodes.title):
        year = title.astext()
        if re.fullmatch(r'\d{4}', year):
            count = counts[year]
            label = 'publication' if count == 1 else 'publications'
            title += nodes.Text(f' ({count} {label})')


def attach_potential_pages(app, doctree):
    if app.env.docname != 'gpumd/input_parameters/potential':
        return
    page = next(doctree.findall(nodes.section))
    for tree in list(doctree.findall(addnodes.toctree)):
        wrapper = tree.parent
        wrapper.parent.remove(wrapper)
        page.append(wrapper)


def prepare_latex(app, doctree, docname):
    if app.builder.format != 'latex':
        return
    for node in list(doctree.findall(addnodes.start_of_file)):
        if node['docname'] in ('bibliography', 'genindex'):
            node.parent.remove(node)
    # Keep index entries with their headings when LaTeX starts a new page.
    for index in list(doctree.findall(addnodes.index)):
        section = index.next_node(lambda n: not isinstance(n, nodes.target),
                                  descend=False, ascend=True)
        if isinstance(section, nodes.section) and any(e[2] in section['ids'] for e in index['entries']):
            index.parent.remove(index)
            section.insert(1, index)


def prepare_input_keywords(app, env):
    # Sphinx compares page titles with plain section titles when merging search hits.
    for page, title in env.longtitles.items():
        if any(title.findall(nodes.literal)):
            env.longtitles[page] = nodes.title('', title.astext())

    app.input_commands = {}
    app.input_groups = {}
    for index, pages in env.toctree_includes.items():
        if not index.endswith('/input_parameters/index'):
            continue
        tree = env.get_doctree(index)
        titles = [node.astext() for node in tree.findall(nodes.rubric)]
        sizes = [len(node['entries']) for node in tree.findall(addnodes.toctree)]
        if len(titles) == len(sizes):
            app.input_groups[index.rsplit('/', 1)[0]] = list(zip(titles, sizes))

        program = index.split('/')[0]
        names = {env.titles[page][0].astext() for page in pages if page in env.titles}
        # A NEP page can document several keywords under one title.
        if program == 'nep':
            entries = env.get_domain('index').entries
            names.update(label.split()[0] for page in pages for _, label, *_ in entries.get(page, ())
                         if label.endswith(' (keyword in nep.in)'))
        command = r'^[ \t]*(?:' + '|'.join(map(re.escape, sorted(names))) + r')(?=\s|$)'
        app.input_commands[program] = re.compile(command, re.MULTILINE)

        class InputLexer(RegexLexer):
            tokens = {'root': [
                (command, Name.Function),
                (r'#.*', Comment),
                (r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(?=\s|$)', Number),
                (r'[ \t]+|\n|\S+', Text),
            ]}

        app.add_lexer(program + '-input', InputLexer)


class IndexCommandSections(SphinxTransform):
    """Index ensemble methods and named output files alongside explicit entries."""

    # Run before Sphinx collects the alphabetical index.
    default_priority = 800

    def apply(self, **kwargs):
        if not self.env.docname.startswith('gpumd/input_parameters/'):
            return
        known = {label.partition(' (')[0] for index in self.document.findall(addnodes.index)
                 for _, label, *_ in index['entries']}
        for section in self.document.findall(nodes.section):
            heading = section[0].astext()
            if heading == 'Syntax' and self.env.docname.startswith('gpumd/input_parameters/ensemble_'):
                names = set(re.findall(r'^ensemble (\w+)', section.astext(), re.MULTILINE))
            elif heading == 'Output':
                names = {node.astext() for node in section.findall(nodes.literal)
                         if re.fullmatch(r'[a-z_]+\.(out|txt|csv|yaml)', node.astext())}
            else:
                continue
            suffix = ' (keyword in run.in)' if heading == 'Syntax' else ' (output file)'
            entries = [('single', name + suffix, section['ids'][0], '', None)
                       for name in sorted(names - known)]
            if entries:
                section += addnodes.index(entries=entries)


def index_search_terms(app, doctree, docname):
    # Search by exact name without changing the labels in the alphabetical index.
    aliases = {
        'gpumd/input_files/model_xyz': ['pbc'],
        'gpumd/input_parameters/ensemble_standard': ['NVT', 'NPT'],
        'gpumd/input_parameters/dump_xyz': ['trajectory'],
        'gpumd/input_parameters/potential_nep': ['qNEP'],
        'nep/input_parameters/model': ['nep_spin', 'nep_temperature', 'qNEP'],
    }.get(docname, [])
    for index in doctree.findall(addnodes.index):
        for i, (kind, label, target, main, key) in enumerate(index['entries']):
            # Secondary IDs render as empty spans. Use the element's own ID for the snippet.
            if target in doctree.ids:
                target = doctree.ids[target]['ids'][0]
            name = label.rsplit('; ', 1)[-1].partition(' (')[0]
            keyword = ' (keyword in ' in label
            filename = name.endswith(('.in', '.xyz')) or (name != label and '.' in name)
            if kind != 'single' or not (keyword or filename):
                index['entries'][i] = (kind, label, target, main, key)
                continue
            if isinstance(index.parent, nodes.document) or target == 'syntax':
                target = ''
            elif isinstance(index.parent, nodes.entry):
                # Include the filename in the search snippet for a table row.
                target = doctree.set_id(index.parent.parent)
            index['entries'][i] = (kind, name, target, 'main', key)
            if keyword and docname.startswith('gpumd/input_parameters/ensemble_'):
                aliases.append('ensemble ' + name)
    if aliases:
        doctree += addnodes.index(entries=[('single', name, '', 'main', None) for name in aliases])


def highlight_input(app, doctree, docname):
    program = docname.split('/')[0]
    command = app.input_commands.get(program)
    if not command or docname.startswith('nep/output_files/'):
        return
    for block in doctree.findall(nodes.literal_block):
        language = block.get('language', 'default')
        if language in ('default', 'text', 'none', 'rst') and command.search(block.astext()):
            block['language'] = program + '-input'


def group_input_keywords(app, page, template, context, doctree):
    groups = app.input_groups.get(page.rpartition('/')[0])
    if not groups:
        return

    def toctree(**options):
        tree = TocTree(app.env).get_toctree_for(page, app.builder, **options)
        if not tree:
            return ''
        entries = [node for node in tree.findall(nodes.list_item)
                   if 'toctree-l3' in node['classes']]
        if entries and len(entries) == sum(size for _, size in groups):
            menu = entries[0].parent
            menu[:] = []
            for title, size in groups:
                links = entries[:size]
                del entries[:size]
                opened = ' open' if any('current' in li['classes'] for li in links) else ''
                start = f'<details{opened}><summary>{escape(title)}</summary>'
                menu += nodes.list_item(
                    '', nodes.raw('', start, format='html'), nodes.bullet_list('', *links),
                    nodes.raw('', '</details>', format='html'))
        return app.builder.render_partial(tree)['fragment']

    context['toctree'] = toctree


def setup_html(app):
    if app.builder.name == 'html':
        app.add_transform(IndexCommandSections)
        app.connect('env-updated', prepare_input_keywords)
        app.connect('doctree-resolved', index_search_terms)
        app.connect('doctree-resolved', highlight_input)
        app.connect('html-page-context', group_input_keywords)


def setup(app):
    app.connect('doctree-read', add_publication_counts, priority=400)
    app.connect('doctree-read', attach_potential_pages, priority=400)
    app.connect('doctree-resolved', prepare_latex)
    app.connect('builder-inited', setup_html)
