import dash
import dash_bootstrap_components as dbc
from dash import html, dcc, Input, Output, State, ALL
import dash_ag_grid as dag
import pandas as pd
import base64, io, re
import plotly.express as px
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_experimental.agents import create_pandas_dataframe_agent
import os
from dotenv import load_dotenv

load_dotenv(".env")

# Initialize Groq Model
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

groq_model = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

def get_fig_from_code(code):
    local_variables = {}
    # Safe execution environment
    safe_globals = {
        "pd": pd,
        "px": px,
        "print": print
    }
    try:
        exec(code, safe_globals, local_variables)
        return local_variables.get('fig')
    except Exception as e:
        print(f"Error executing code: {e}")
        return None

# Parse Upload file
def parse_contents(contents, filename):
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        if 'csv' in filename:
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
        elif 'xls' in filename:
            df = pd.read_excel(io.BytesIO(decoded), engine='openpyxl')
        else:
            return html.Div("Unsupported file type"), None
    except Exception as e:
        return html.Div(['Error processing file:  ' + str(e)]), None
    
    grid = html.Div([
        html.H5(filename),
        dag.AgGrid(
            rowData=df.to_dict("records"),
            columnDefs=[{"field": i} for i in df.columns],
            defaultColDef={"filter": True, "sortable": True, "floatingFilter": True}
        ),
        html.Hr()
    ])
    return grid, df.to_dict('records')

# Initialize Dash App
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], suppress_callback_exceptions=True)

# Layout
app.layout = dbc.Container([
    dbc.NavbarSimple(brand="Unified AI Dashboard", color="primary", dark=True, className="mb-4"),
    dbc.Card([
        dbc.CardHeader(html.H4("Upload Your Data")),
        dbc.CardBody([
            dcc.Upload(
                id='upload-data',
                children=html.Div(['Drag and Drop or ', html.A('Select Files')]),
                style={
                    'width': '100%', 'height': '60px', 'lineHeight': '60px',
                    'borderWidth': '1px', 'borderStyle': 'dashed',
                    'borderRadius': '5px', 'textAlign': 'center', 'margin': '10px'
                }
            ),
            html.Div(id="output-grid")
        ])
    ], className="mb-4"),
    
    # 2-Column Layout
    dbc.Row([
        # Left Column: Insights Chatbot
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Chat with Data")),
                dbc.CardBody([
                    # Chat History Display
                    html.Div(
                        id="chat-display",
                        style={
                            "height": "500px", 
                            "overflow-y": "auto", 
                            "padding": "10px", 
                            "border": "1px solid #ddd", 
                            "borderRadius": "5px",
                            "marginBottom": "10px",
                            "backgroundColor": "#f9f9f9"
                        }
                    ),
                    # Input Area
                    dbc.InputGroup([
                        dbc.Input(id="insight-input", placeholder="Type your question...", type="text"),
                        dbc.Button("Send", id="insight-btn", color="primary"),
                    ]),
                    dcc.Loading(html.Div(id="loading-output")) # Hidden loading trigger
                ])
            ])
        ], width=6),
        
        # Right Column: Visualization
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H4("Create Visualization")),
                dbc.CardBody([
                    dcc.Textarea(
                        id='viz-input', 
                        placeholder="e.g., Create a bar chart of total sales by product category",
                        style={'width': '100%', 'height': 80}, 
                        className="mb-3"
                    ),
                    dbc.Button('Generate Plot', id='viz-btn', color="success", className="mb-3"),
                    dcc.Loading([
                        html.Div(id='viz-figure', style={"marginBottom": "20px"}),
                        html.Div(
                            id='viz-content',
                            style={
                                "maxHeight": "300px",
                                "overflow-y": "auto",
                                "padding": "10px",
                                "backgroundColor": "#f8f9fa",
                                "borderRadius": "5px",
                                "border": "1px solid #ddd"
                            }
                        )
                    ])
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    # Stores
    dcc.Store(id='stored-data'),
    dcc.Store(id='stored-file-name'),
    dcc.Store(id='stored-figure'),
    dcc.Store(id='chat-history', data=[]), # Store for chat history
    
    html.Footer([
        html.P("Powered by Langchain + Plotly + Dash + Groq", style={"textAlign": "center", "color": "#888"})
    ])
], fluid=True)

# File Upload Callback
@app.callback(
    Output('output-grid', 'children'),
    Output('stored-data', 'data'),
    Output('stored-file-name', 'data'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_output(contents, filename):
    if contents is not None:
        grid, data = parse_contents(contents, filename)
        return grid, data, filename
    return None, None, None

# Insights Chatbot Callback
@app.callback(
    Output('chat-display', 'children'),
    Output('chat-history', 'data'),
    Output('insight-input', 'value'),
    Input('insight-btn', 'n_clicks'),
    State('insight-input', 'value'),
    State('stored-data', 'data'),
    State('chat-history', 'data'),
    prevent_initial_call=True
)
def chat_interaction(_, question, file_data, chat_history):
    print(f"DEBUG: chat_interaction called with question: {question}")
    
    if not chat_history:
        chat_history = []
        
    if file_data is None:
        # Add system message if no file
        chat_history.append({"role": "system", "content": "Please upload a file first."})
        return render_chat(chat_history), chat_history, ""
        
    if not question:
        return dash.no_update, dash.no_update, dash.no_update
    
    # Add User Message to History
    chat_history.append({"role": "user", "content": question})
    
    print("DEBUG: Creating DataFrame")
    df = pd.DataFrame(file_data)
    
    print("DEBUG: Creating Agent")
    # Create agent
    query_agent = create_pandas_dataframe_agent(
        llm=groq_model,
        df=df,
        verbose=True,
        allow_dangerous_code=True,
        max_iterations=15,
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )
    
    # Construct Context from History
    # We take the last few exchanges to keep context window manageable
    context_messages = chat_history[-6:] # Last 3 turns (User + AI)
    context_str = ""
    for msg in context_messages[:-1]: # Exclude the current question which is last
        role = "User" if msg['role'] == 'user' else "Assistant"
        context_str += f"{role}: {msg['content']}\n"
    
    full_prompt = f"""
    Previous conversation context:
    {context_str}
    
    Current Question: {question}
    
    Answer the current question taking into account the previous conversation context if relevant.
    """
    
    try:
        print("DEBUG: Invoking Agent")
        response = query_agent.invoke({"input": full_prompt})
        print("DEBUG: Agent Invoked Successfully")
        answer = response.get("output", "No output returned")
        intermediate_steps = response.get("intermediate_steps", [])
        
        # Extract code
        code_snippets = []
        for step in intermediate_steps:
            action = step[0]
            if hasattr(action, 'tool_input'):
                code = action.tool_input
                if isinstance(code, str):
                    code = code.strip()
                    code = re.sub(r'^```python', '', code)
                    code = re.sub(r'^```', '', code)
                    code = re.sub(r'```$', '', code)
                    code_snippets.append(code.strip())

        formatted_code = "\n\n".join([f"```python\n{c}\n```" for c in code_snippets])
        
        # Construct AI Response Content
        ai_content = f"{answer}\n\n**Generated Code:**\n{formatted_code}"
        chat_history.append({"role": "assistant", "content": ai_content})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"DEBUG: Error in chat_interaction: {e}")
        chat_history.append({"role": "assistant", "content": f"Error: {str(e)}"})

    return render_chat(chat_history), chat_history, ""

def render_chat(history):
    messages = []
    for msg in history:
        if msg['role'] == 'user':
            messages.append(
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody(dcc.Markdown(msg['content']))
                        ], color="primary", inverse=True, className="mb-2")
                    ], width={"size": 9, "offset": 3})
                ])
            )
        elif msg['role'] == 'assistant':
            messages.append(
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody(dcc.Markdown(msg['content']))
                        ], color="light", className="mb-2")
                    ], width=9)
                ])
            )
        else: # System
             messages.append(
                dbc.Row([
                    dbc.Col([
                        dbc.Alert(msg['content'], color="warning", className="mb-2")
                    ], width=12)
                ])
            )
    return messages

# Visualization Callback
@app.callback(
    Output('stored-figure', 'data'),
    Output('viz-figure', 'children'),
    Output('viz-content', 'children'),
    Input('viz-btn', 'n_clicks'),
    State('viz-input', 'value'),
    State('stored-data', 'data'),
    State('stored-file-name', 'data'),
    prevent_initial_call=True
)
def create_visualization(__, user_input, file_data, file_name):
    print(f"DEBUG: create_visualization called with input: {user_input}")
    if not file_data:
        print("DEBUG: No file data")
        return None, "", "Please upload data first."
        
    df = pd.DataFrame(file_data)
    df_5_rows = df.head()
    csv_string = df_5_rows.to_string(index=False)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a data visualization expert using Plotly Express. "
         "The data is provided as a dataframe named 'df'. "
         "Here are the first 5 rows:\n{data}\n"
         "Generate Python code to create a Plotly figure named 'fig' based on the user's request. "
         "IMPORTANT STYLING REQUIREMENTS:\n"
         "1. For bar charts: ALWAYS use the color parameter to assign different colors to each category\n"
         "   Example: px.bar(df, x='ProductCategory', y='TotalAmount', color='ProductCategory')\n"
         "2. Use DARK, SATURATED color schemes that are visible on white backgrounds:\n"
         "   - Best options: px.colors.qualitative.D3 or px.colors.qualitative.G10\n"
         "   - Add parameter: color_discrete_sequence=px.colors.qualitative.D3\n"
         "3. Set height=600 for better visibility\n"
         "4. Use template='plotly_white' for clean white background\n"
         "5. Complete example:\n"
         "   fig = px.bar(df, x='ProductCategory', y='TotalAmount', color='ProductCategory', \n"
         "                color_discrete_sequence=px.colors.qualitative.D3, height=600, template='plotly_white')\n"
         "   fig.update_layout(showlegend=True, font=dict(size=14), plot_bgcolor='white', paper_bgcolor='white')\n"
         "6. DO NOT use update_traces to change marker colors - let the color parameter handle it\n"
         "Do NOT use fig.show(). Just create the 'fig' object. "
         "Return ONLY the Python code, wrapped in ```python ... ``` blocks."
         ),
         ("human", "{input}"),
    ])
    
    chain = prompt | groq_model
    
    try:
        response = chain.invoke(
            {
                "input": user_input,
                "data": csv_string
            },
        )
        result_output = response.content
        
        code_block_match = re.search(r'```(?:[Pp]ython)?(.*?)```', result_output, re.DOTALL)
        if code_block_match:
            code_block = code_block_match.group(1).strip()
            # Clean up potential fig.show()
            cleaned_code = re.sub(r'(?m)^\\s*fig\\.show\\(\\)\\s*$', '', code_block)
            
            # Execute code to get fig
            # We need to pass the full df to the execution environment
            local_variables = {}
            safe_globals = {"pd": pd, "px": px, "df": df}
            
            exec(cleaned_code, safe_globals, local_variables)
            fig = local_variables.get('fig')
            
            if fig:
                # Force dark, vibrant colors ONLY for bar charts
                dark_colors = [
                    '#1f77b4',  # Strong blue
                    '#ff7f0e',  # Strong orange
                    '#2ca02c',  # Strong green
                    '#d62728',  # Strong red
                    '#9467bd',  # Strong purple
                    '#8c564b',  # Strong brown
                    '#e377c2',  # Strong pink
                    '#7f7f7f',  # Strong gray
                    '#bcbd22',  # Strong yellow-green
                    '#17becf'   # Strong cyan
                ]
                
                # Update only bar chart traces with dark colors
                for i, trace in enumerate(fig.data):
                    if trace.type == 'bar':  # Only apply to bar charts
                        color_idx = i % len(dark_colors)
                        trace.marker.color = dark_colors[color_idx]
                
                # Ensure white background
                fig.update_layout(
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font=dict(size=14)
                )
                
                code_display = html.Div([
                    html.H5("Generated Python Code:", style={"marginTop": "10px"}),
                    dcc.Markdown(f"```python\n{cleaned_code}\n```")
                ])
                return fig.to_dict(), dcc.Graph(figure=fig), code_display
            else:
                code_display = html.Div([
                    html.H5("Generated Python Code (Failed to create fig):", style={"marginTop": "10px"}),
                    dcc.Markdown(f"```python\n{cleaned_code}\n```")
                ])
                return None, html.Div("No figure object created."), code_display
        else:
            return None, "", html.Div([
                html.H5("Response:", style={"color": "red"}),
                dcc.Markdown(result_output)
            ])
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"DEBUG: Error in create_visualization: {e}")
        return None, html.Div(f"Error: {str(e)}"), ""

if __name__ == '__main__':
    app.run(debug=True, port=8050)